"""PPO + GAE (style CleanRL), environnements et réseau sur le même device.

La boucle chaude ne fait aucune copie CPU : les statistiques de parties sont
accumulées sur le device et rapatriées une seule fois par update.
"""

import copy
import json
import subprocess
import threading
import time
from contextlib import AbstractContextManager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import safetensors.torch
import torch
from torch import Tensor
from torch.distributions import Categorical

from snakebrain.env.vec_env import CAUSE_LABELS, CAUSE_WIN, VecSnakeEnv
from snakebrain.live.state import LiveState
from snakebrain.model.encoder import BoardEncoderV2, EgocentricEncoderV1
from snakebrain.model.network import CnnActorCriticV1, ResNetActorCriticV2
from snakebrain.model.snk_format import (
    Encoder,
    make_manifest,
    read_snk,
    save_snk,
    save_tensors_file,
)
from snakebrain.rng import mix
from snakebrain.train.config import TrainConfig
from snakebrain.train.curriculum import Curriculum
from snakebrain.train.evaluate import evaluate, validate_win_streak
from snakebrain.train.rewards import compute_rewards
from snakebrain.train.throttle import GpuThrottle


def resolve_device(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def _git_hash() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=2, check=True
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


class Trainer:
    def __init__(
        self,
        cfg: TrainConfig,
        run_dir: Path,
        live: LiveState,
        *,
        resume: bool,
        init_from: Path | None = None,
        init_only: tuple[str, ...] = (),
    ) -> None:
        self.cfg = cfg
        self.run_dir = run_dir
        self.ckpt_dir = run_dir / "checkpoints"
        self.live = live
        self.device = resolve_device(cfg.device)
        self.throttle = GpuThrottle(cfg.gpu_duty, self.device, cfg.gpu_max_util)
        if cfg.gpu_max_vram_gb is not None and self.device.type == "cuda":
            total = torch.cuda.get_device_properties(self.device.index or 0).total_memory
            frac = min(cfg.gpu_max_vram_gb * 2**30 / total, 1.0)
            torch.cuda.set_per_process_memory_fraction(frac, self.device.index or 0)
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        torch.manual_seed(cfg.seed)
        self.encoder: Encoder
        if cfg.env.encoder == BoardEncoderV2.id:
            self.encoder = BoardEncoderV2(cfg.env.max_size, self.device)
        else:
            self.encoder = EgocentricEncoderV1(cfg.env.max_size, self.device)
        if cfg.network.arch == ResNetActorCriticV2.id:
            self.net: torch.nn.Module = ResNetActorCriticV2(
                channels=cfg.network.channels,
                dilations=cfg.network.dilations,
                hidden=cfg.network.hidden,
                in_channels=self.encoder.n_channels,
                n_scalars=self.encoder.n_scalars,
                se_every=cfg.network.se_every,
            )
        else:
            self.net = CnnActorCriticV1(
                self.encoder.window,
                cfg.network.conv,
                cfg.network.hidden,
                in_channels=self.encoder.n_channels,
                n_scalars=self.encoder.n_scalars,
            )
        self._nhwc = self.device.type == "cuda"
        if self._nhwc:
            self.net.to(self.device, memory_format=torch.channels_last)
        else:
            self.net.to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.ppo.lr, eps=1e-5)
        self.manifest = make_manifest(
            name=cfg.name,
            max_size=cfg.env.max_size,
            conv=cfg.network.conv,
            hidden=cfg.network.hidden,
            starve_factor=cfg.env.starve_limit_factor,
            encoder_id=self.encoder.id,
            network_id=cfg.network.arch,
            channels=cfg.network.channels,
            dilations=cfg.network.dilations,
            se_every=cfg.network.se_every,
        )

        self.update = 0
        self.global_step = 0
        self.best_eval: float | None = None
        self.last_eval: dict[str, Any] | None = None
        self.validation_best = 0
        self.validated = False
        self.elapsed_before = 0.0
        self.curriculum = Curriculum(cfg.curriculum)
        self.size_win: dict[int, float] = {}  # taux de victoire glissant par largeur
        if resume:
            self._load()
        elif init_from is not None:
            self._init_from(init_from, init_only)

        self.step_net: torch.nn.Module = (
            torch.compile(self.net)  # type: ignore[assignment]
            if (cfg.ppo.compile and self.device.type == "cuda")
            else self.net
        )
        self.ref_net: torch.nn.Module | None = None
        if cfg.ppo.kl_ref_coef > 0.0:
            ref = copy.deepcopy(self.net)
            ref.eval()
            for param in ref.parameters():
                param.requires_grad_(False)
            self.ref_net = (
                torch.compile(ref)  # type: ignore[assignment]
                if (cfg.ppo.compile and self.device.type == "cuda")
                else ref
            )

        env_seed = mix(cfg.seed, self.update)  # nouvelles parties à chaque reprise
        self.env = VecSnakeEnv(
            cfg.env.num_envs,
            cfg.env.max_size,
            seed=env_seed,
            device=self.device,
            size_range=self.curriculum.range,
            starve_factor=cfg.env.starve_limit_factor,
            square=cfg.env.square,
            random_start=cfg.env.random_start,
            start_length=cfg.env.start_length,
            square_prob=cfg.env.square_prob,
            track_trap=cfg.rewards.trap != 0.0 or cfg.rewards.trap_fill_penalty != 0.0,
        )
        self.encoder.hide_hunger = not cfg.env.observe_hunger
        if cfg.env.replay_prob > 0.0:
            self.env.enable_replay(
                cfg.env.replay_capacity, cfg.env.replay_prob, cfg.env.replay_fail_lookback
            )
        self._apply_size_weights()
        live.curriculum = self.curriculum.range
        live.best_eval = self.best_eval
        live.best_by = cfg.logging.best_by
        live.validation = {
            "target": cfg.stop.win_streak,
            "min_win_rate": cfg.stop.min_win_rate,
            "best": self.validation_best,
            "last": None,
            "update": None,
            "sizes": list(cfg.stop_sizes),
            "square": cfg.env.square,
        }
        live.elapsed_before = self.elapsed_before
        live.publish_weights(self.net)

    # ---------------------------------------------------------- persistance

    def _load(self) -> None:
        snk = read_snk(self.ckpt_dir / "last.snk")
        self.net.load_state_dict(snk.weights)
        opt_path = self.run_dir / "optimizer.safetensors"
        if opt_path.exists():
            self._load_optimizer(opt_path)
        st = json.loads((self.run_dir / "state.json").read_text())
        self.update = st["update"]
        self.global_step = st["global_step"]
        self.best_eval = st.get("best_eval")
        if st.get("best_by", "mean") != self.cfg.logging.best_by:
            self.best_eval = None  # le critère a changé : le prochain éval devient la référence
        self.validation_best = st.get("validation_best", 0)
        self.last_eval = st.get("last_eval")
        self.elapsed_before = st.get("elapsed_seconds", 0.0)
        self.curriculum = Curriculum(self.cfg.curriculum, tuple(st["curriculum"]))  # type: ignore[arg-type]
        self.curriculum.recent.extend(st.get("curriculum_recent", []))
        self.size_win = {int(k): v for k, v in st.get("size_win", {}).items()}
        for m in st.get("metrics_tail", []):
            self.live.add_metrics(m)
        for e in st.get("evals_tail", []):
            self.live.add_eval(e)
        self.live.log(f"reprise à l'update {self.update} ({self.global_step:,} pas)")

    def _init_from(self, path: Path, only: tuple[str, ...] = ()) -> None:
        """Démarrage à chaud : copie les poids d'un autre .snk dont la forme correspond
        (limités aux noms qui commencent par `only` si donné, ex. ("conv",)) ;
        les autres restent initialisés au hasard."""
        src = read_snk(path).weights
        own = self.net.state_dict()
        copied = [
            k
            for k, v in src.items()
            if k in own and own[k].shape == v.shape and (not only or k.startswith(only))
        ]
        for k in copied:
            own[k] = src[k].to(own[k].dtype)
        self.net.load_state_dict(own)
        skipped = sorted(set(own) - set(copied))
        self.live.log(
            f"init depuis {path.name} : {len(copied)}/{len(own)} tenseurs repris"
            + (f", réinitialisés : {', '.join(skipped)}" if skipped else "")
        )

    def _load_optimizer(self, path: Path) -> None:
        tensors = safetensors.torch.load_file(str(path), device=str(self.device))
        sd = self.opt.state_dict()
        state: dict[int, dict[str, Tensor]] = {}
        for key, t in tensors.items():
            pid, name = key.split(".", 1)
            state.setdefault(int(pid), {})[name] = t
        for st in state.values():
            if "step" in st:
                st["step"] = st["step"].cpu()
        sd["state"] = state
        self.opt.load_state_dict(sd)

    def _training_json(self) -> dict[str, Any]:
        return {
            "config": self.cfg.model_dump(mode="json"),
            "rewards": self.cfg.rewards.model_dump(mode="json"),
            "update": self.update,
            "global_step": self.global_step,
            "curriculum": list(self.curriculum.range),
            "last_eval": self.last_eval,
            "best_eval": self.best_eval,
            "best_by": self.cfg.logging.best_by,
            "validation_best": self.validation_best,
            "validated": self.validated,
            "saved_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git": _git_hash(),
        }

    def save(self, *, periodic: bool, best: bool = False) -> None:
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        training = self._training_json()
        weights = self.net.state_dict()
        save_snk(self.ckpt_dir / "last.snk", self.manifest, weights, training)
        if periodic:
            save_snk(self.ckpt_dir / f"update_{self.update}.snk", self.manifest, weights, training)
        if best:
            save_snk(self.ckpt_dir / "best.snk", self.manifest, weights, training)
        opt_tensors = {
            f"{pid}.{name}": v
            for pid, st in self.opt.state_dict()["state"].items()
            for name, v in st.items()
            if isinstance(v, Tensor)
        }
        save_tensors_file(
            self.run_dir / "optimizer.safetensors", opt_tensors, {"update": str(self.update)}
        )
        with self.live.lock:
            metrics_tail = list(self.live.metrics)[-200:]
            evals_tail = list(self.live.evals)[-20:]
        state = {
            "update": self.update,
            "global_step": self.global_step,
            "curriculum": list(self.curriculum.range),
            "curriculum_recent": list(self.curriculum.recent),
            "size_win": {str(k): v for k, v in sorted(self.size_win.items())},
            "best_eval": self.best_eval,
            "best_by": self.cfg.logging.best_by,
            "validation_best": self.validation_best,
            "validated": self.validated,
            "last_eval": self.last_eval,
            "elapsed_seconds": self.live.elapsed(),
            "metrics_tail": metrics_tail,
            "evals_tail": evals_tail,
        }
        tmp = self.run_dir / "state.json.tmp"
        tmp.write_text(json.dumps(state, ensure_ascii=False))
        tmp.replace(self.run_dir / "state.json")

    # ---------------------------------------------------------- entraînement

    def _autocast(self) -> AbstractContextManager[Any]:
        if self.device.type == "cuda" and self.cfg.ppo.amp:
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def run(self, stop: threading.Event) -> None:
        try:
            self._run(stop)
        except Exception as e:  # remonté à la vue live
            import traceback

            self.live.error = f"{e!r}\n{traceback.format_exc()}"
            self.live.log(f"ERREUR : {e!r}")
            raise
        finally:
            self.live.finished = True

    def _run(self, stop: threading.Event) -> None:
        cfg, p = self.cfg, self.cfg.ppo
        dev = self.device
        t_len, n = p.rollout_steps, cfg.env.num_envs
        batch = t_len * n
        mb = min(p.minibatch_size, batch)
        s = self.encoder.window
        n_ch = self.encoder.n_channels
        n_sc = self.encoder.n_scalars
        obs_dtype = torch.float16 if dev.type == "cuda" else torch.float32

        obs_buf = torch.zeros(t_len, n, n_ch, s, s, dtype=obs_dtype, device=dev)
        sc_buf = torch.zeros(t_len, n, n_sc, device=dev)
        act_buf = torch.zeros(t_len, n, dtype=torch.int64, device=dev)
        logp_buf = torch.zeros(t_len, n, device=dev)
        ref_logp_buf = (
            torch.zeros(t_len, n, 3, dtype=obs_dtype, device=dev)
            if self.ref_net is not None
            else None
        )
        val_buf = torch.zeros(t_len, n, device=dev)
        rew_buf = torch.zeros(t_len, n, device=dev)
        term_buf = torch.zeros(t_len, n, device=dev)
        ep_done = torch.zeros(t_len, n, dtype=torch.bool, device=dev)
        ep_score = torch.zeros(t_len, n, dtype=torch.int64, device=dev)
        ep_fill = torch.zeros(t_len, n, device=dev)
        ep_cause = torch.zeros(t_len, n, dtype=torch.int64, device=dev)
        ep_width = torch.zeros(t_len, n, dtype=torch.int64, device=dev)
        ep_height = torch.zeros(t_len, n, dtype=torch.int64, device=dev)
        ep_replay = torch.zeros(t_len, n, dtype=torch.bool, device=dev)

        obs, sc = self.encoder.encode(self.env.board())
        self.live.set_status("entraînement")
        self.live.log(
            f"device {dev}, {n} parties en parallèle, curriculum "
            f"{self.curriculum.lo}–{self.curriculum.hi}"
        )

        while self.global_step < p.total_steps and not stop.is_set():
            t0 = time.perf_counter()
            self.throttle.reset()
            if p.anneal_lr:
                frac = max(1.0 - self.global_step / p.total_steps, 0.0)
                self.opt.param_groups[0]["lr"] = frac * p.lr

            # ---- collecte
            aborted = False
            with torch.no_grad():
                for t in range(t_len):
                    if stop.is_set():
                        aborted = True
                        break
                    obs_buf[t] = obs
                    sc_buf[t] = sc
                    obs_in = obs.to(memory_format=torch.channels_last) if self._nhwc else obs
                    with self._autocast():
                        logits, value = self.step_net(obs_in, sc)
                        if self.ref_net is not None and ref_logp_buf is not None:
                            ref_logits, _ = self.ref_net(obs_in, sc)
                            ref_logp_buf[t] = torch.nn.functional.log_softmax(
                                ref_logits.float(), dim=-1
                            ).to(obs_dtype)
                    dist = Categorical(logits=logits.float())
                    action = dist.sample()
                    act_buf[t] = action
                    logp_buf[t] = dist.log_prob(action)
                    val_buf[t] = value.float()
                    info = self.env.step(action)
                    rew_buf[t] = compute_rewards(info, cfg.rewards, self.global_step)
                    term_buf[t] = info.done.float()
                    ep_done[t] = info.done
                    ep_score[t] = info.score
                    ep_fill[t] = info.length.float() / (info.width * info.height).float()
                    ep_cause[t] = info.death_cause
                    ep_width[t] = info.width
                    ep_height[t] = info.height
                    if info.replayed is not None:
                        ep_replay[t] = info.replayed
                    obs, sc = self.encoder.encode(self.env.board())
                    if t % 4 == 3:  # synchro peu fréquente : garde le CPU en avance sur le GPU
                        self.throttle.tick()
                if aborted:
                    break
                obs_in = obs.to(memory_format=torch.channels_last) if self._nhwc else obs
                with self._autocast():
                    _, next_value = self.step_net(obs_in, sc)
                next_value = next_value.float()

                adv = torch.zeros_like(rew_buf)
                last = torch.zeros(n, device=dev)
                for t in reversed(range(t_len)):
                    nv = next_value if t == t_len - 1 else val_buf[t + 1]
                    nonterm = 1.0 - term_buf[t]
                    delta = rew_buf[t] + p.gamma * nv * nonterm - val_buf[t]
                    last = delta + p.gamma * p.gae_lambda * nonterm * last
                    adv[t] = last
                returns = adv + val_buf
            self.global_step += batch
            t_collect = time.perf_counter() - t0
            if cfg.env.replay_prob > 0.0:
                self.env.capture(
                    cfg.env.replay_capture, cfg.env.replay_min_fill, cfg.env.replay_fill_power
                )

            # ---- optimisation
            b_obs = obs_buf.reshape(batch, n_ch, s, s)
            b_sc = sc_buf.reshape(batch, n_sc)
            b_act, b_logp = act_buf.reshape(-1), logp_buf.reshape(-1)
            b_ref_logp = ref_logp_buf.reshape(batch, 3) if ref_logp_buf is not None else None
            b_adv, b_ret = adv.reshape(-1), returns.reshape(-1)
            stats = torch.zeros(5, device=dev)  # pg, v, entropy, kl, clipfrac
            n_mb = 0
            for _ in range(p.epochs):
                perm = torch.randperm(batch, device=dev)
                for start in range(0, batch - mb + 1, mb):
                    idx = perm[start : start + mb]
                    mb_obs = b_obs[idx].float()
                    if self._nhwc:
                        mb_obs = mb_obs.to(memory_format=torch.channels_last)
                    with self._autocast():
                        logits, new_v = self.step_net(mb_obs, b_sc[idx])
                    dist = Categorical(logits=logits.float())
                    new_logp = dist.log_prob(b_act[idx])
                    entropy = dist.entropy().mean()
                    log_ratio = new_logp - b_logp[idx]
                    ratio = log_ratio.exp()
                    a = b_adv[idx]
                    a = (a - a.mean()) / (a.std() + 1e-8)
                    pg_loss = torch.max(-a * ratio, -a * ratio.clamp(1 - p.clip, 1 + p.clip)).mean()
                    v_loss = torch.nn.functional.smooth_l1_loss(new_v.float(), b_ret[idx], beta=2.0)
                    loss = pg_loss - p.ent_coef * entropy + p.vf_coef * v_loss
                    if self.ref_net is not None and b_ref_logp is not None and p.kl_ref_coef > 0.0:
                        cur_lp = torch.nn.functional.log_softmax(logits.float(), dim=-1)
                        ref_lp = b_ref_logp[idx].float()
                        kl_ref = (ref_lp.exp() * (ref_lp - cur_lp)).sum(dim=-1).mean()
                        loss = loss + p.kl_ref_coef * kl_ref
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), p.max_grad_norm)
                    self.opt.step()
                    self.throttle.tick()
                    with torch.no_grad():
                        kl = ((ratio - 1) - log_ratio).mean()
                        clipfrac = ((ratio - 1).abs() > p.clip).float().mean()
                        stats += torch.stack([pg_loss, v_loss, entropy, kl, clipfrac]).detach()
                    n_mb += 1
            self.update += 1

            # ---- statistiques (une seule synchronisation)
            stats_l = (stats / max(n_mb, 1)).tolist()
            # les parties reparties d'un état mémorisé sont exclues des statistiques
            fresh = ep_done & ~ep_replay
            replay_done = ep_done & ep_replay
            replay_wins = (replay_done & (ep_cause == CAUSE_WIN)).sum()
            n_replay_t = replay_done.sum()
            scores = ep_score[fresh].tolist()
            fills = ep_fill[fresh].tolist()
            causes = ep_cause[fresh].tolist()
            widths = ep_width[fresh].tolist()
            heights = ep_height[fresh].tolist()
            n_replay, n_replay_win = int(n_replay_t), int(replay_wins)
            dt = time.perf_counter() - t0
            n_ep = len(scores)
            deaths = {label: 0.0 for label in CAUSE_LABELS[1:]}
            for c in causes:
                deaths[CAUSE_LABELS[c]] += 1 / n_ep
            metrics: dict[str, Any] = {
                "update": self.update,
                "global_step": self.global_step,
                "sps": batch / dt,
                "collect_sps": batch / max(t_collect, 1e-9),
                "episodes": n_ep,
                "replay_episodes": n_replay,
                "replay_win_rate": n_replay_win / n_replay if n_replay else None,
                "mean_score": sum(scores) / n_ep if n_ep else None,
                "max_score": max(scores) if n_ep else None,
                "fill_ratio": sum(fills) / n_ep if n_ep else None,
                "deaths": deaths,
                "policy_loss": stats_l[0],
                "value_loss": stats_l[1],
                "entropy": stats_l[2],
                "approx_kl": stats_l[3],
                "clipfrac": stats_l[4],
                "lr": self.opt.param_groups[0]["lr"],
                "gpu_duty": self.throttle.duty if self.throttle.active else None,
                "gpu_util": self.throttle.util,
                "curriculum": list(self.curriculum.range),
            }
            self._record_sizes(widths, heights, causes)
            if self.curriculum.record(fills):
                self.env.set_size_range(*self.curriculum.range)
                self._apply_size_weights()
                self.live.curriculum = self.curriculum.range
                self.live.log(f"curriculum élargi : {self.curriculum.lo}–{self.curriculum.hi}")
            self.live.add_metrics(metrics)
            self.live.publish_weights(self.net)

            # ---- éval et checkpoints
            best = False
            if self.update % cfg.logging.eval_every_updates == 0:
                best = self._evaluate()
            if self.update % cfg.logging.checkpoint_every_updates == 0 or best:
                periodic = self.update % cfg.logging.checkpoint_every_updates == 0
                self.save(periodic=periodic, best=best)
                if periodic:
                    self.live.log(f"checkpoint update_{self.update}.snk")
            if self.validated:
                break

        self.throttle.close()
        self.live.set_status("sauvegarde")
        self.save(periodic=False)
        if self.validated:
            final = self.ckpt_dir / "final.snk"
            save_snk(final, self.manifest, self.net.state_dict(), self._training_json())
            n, rate = cfg.stop.win_streak, cfg.stop.min_win_rate
            goal = f"{n} victoires d'affilée" if rate >= 1.0 else f"≥ {rate:.0%} sur {n} parties"
            self.live.log(f"✔ MODÈLE VALIDÉ : {goal} → final.snk")
            self.live.set_status("validé ✔")
            return
        done = self.global_step >= p.total_steps
        self.live.log("entraînement terminé" if done else "arrêt : last.snk sauvegardé")
        self.live.set_status("terminé" if done else "arrêté")

    def _record_sizes(self, widths: list[int], heights: list[int], causes: list[int]) -> None:
        """Taux de victoire glissant par dimension (largeur et hauteur ; les carrés comptent
        double pour bien cibler les grilles carrées difficiles comme 5×5 ou 21×21)."""
        cc = self.cfg.curriculum
        if not cc.adaptive or not widths:
            return
        per: dict[int, list[int]] = {}
        for w, h, c in zip(widths, heights, causes, strict=True):
            won = int(c == CAUSE_WIN)
            per.setdefault(w, []).append(won)
            if not self.cfg.env.square:
                per.setdefault(h, []).append(won)
        for dim, wins in per.items():
            rate = sum(wins) / len(wins)
            old = self.size_win.get(dim)
            k = 1.0 - (1.0 - cc.adaptive_ema) ** len(wins)  # poids selon le nombre de parties
            self.size_win[dim] = rate if old is None else old + k * (rate - old)
        if self.update % 5 == 0:
            self._apply_size_weights()

    def _apply_size_weights(self) -> None:
        cc = self.cfg.curriculum
        if not cc.adaptive:
            return
        lo, hi = self.curriculum.range
        # Compense la durée des parties (∝ taille²) : sans cela les petites grilles
        # reçoivent < 0,1 % des transitions PPO et subissent un oubli catastrophique.
        weights = [
            max(1.0 - self.size_win.get(s, 0.0), cc.adaptive_floor) * (hi / s) ** 1.5
            for s in range(lo, hi + 1)
        ]
        self.env.set_size_weights(weights)
        total = sum(weights)
        self.live.size_weights = {
            s: w / total for s, w in zip(range(lo, hi + 1), weights, strict=True)
        }

    def _evaluate(self) -> bool:
        self.live.set_status("évaluation")
        self.throttle.reset()
        self.net.eval()
        lg = self.cfg.logging
        res = evaluate(
            self.net,
            self.encoder,
            lg.eval_sizes,
            lg.eval_episodes,
            device=self.device,
            starve_factor=self.cfg.env.starve_limit_factor,
            max_steps=lg.eval_max_steps,
            amp=self.device.type == "cuda" and self.cfg.ppo.amp,
            tick=self.throttle.tick,
        )
        self.net.train()
        res["update"] = self.update
        res["global_step"] = self.global_step
        self.last_eval = res
        self.live.add_eval(res)
        key = self.cfg.logging.best_by
        best = self.best_eval is None or res[key] > self.best_eval
        if key == "win_rate":
            sizes = "  ".join(f"{k}:{v['win_rate']:.0%}" for k, v in res["per_size"].items())
            sizes = f"victoires {res['win_rate']:.1%}  " + sizes
        else:
            sizes = "  ".join(f"{k}:{v['mean']:.1f}" for k, v in res["per_size"].items())
        if best:
            self.best_eval = res[key]
            self.live.best_eval = self.best_eval
            self.live.log(f"éval {sizes}  ★ record → best.snk")
        else:
            self.live.log(f"éval {sizes}")
        if self.cfg.curriculum.adaptive:
            # Réinjecte les taux gloutons d'éval : détecte immédiatement les grilles
            # qui bouclent en argmax même si l'entraînement stochastique les réussit.
            for k, v in res["per_size"].items():
                dims = [int(x) for x in k.split("x")] if "x" in k else [int(k)]
                for d in dims:
                    old = self.size_win.get(d, 1.0)
                    self.size_win[d] = min(old, float(v["win_rate"]))
            self._apply_size_weights()
            if self.size_win:
                hard = sorted(self.size_win.items(), key=lambda kv: kv[1])[:4]
                self.live.log(
                    "victoires entraînement : "
                    + "  ".join(f"{s}×{s} {r:.0%}" for s, r in sorted(hard))
                    + " (les plus dures)"
                )
        if self.cfg.stop.win_streak > 0:
            self._validate()
        self.net.train()
        self.live.set_status("entraînement")
        return best

    def _validate(self) -> None:
        """Critère d'arrêt : N parties gloutonnes d'affilée remplies à 100 %."""
        self.live.set_status("validation")
        target = self.cfg.stop.win_streak
        self.net.eval()
        wins, ok = validate_win_streak(
            self.net,
            self.encoder,
            target,
            self.cfg.stop_sizes,
            device=self.device,
            seed=mix(self.cfg.seed, 0x5A11, self.update),
            starve_factor=self.cfg.env.starve_limit_factor,
            amp=self.device.type == "cuda" and self.cfg.ppo.amp,
            max_losses=self.cfg.stop.max_losses,
            square=self.cfg.env.square,
            tick=self.throttle.tick,
        )
        with self.live.lock:
            self.live.validation.update(last=wins, update=self.update)
        if wins > self.validation_best:
            self.validation_best = wins
            with self.live.lock:
                self.live.validation["best"] = wins
            if wins > 0:
                self.live.log(f"validation : record {wins}/{target} victoires")
        if ok:
            self.validated = True


def param_count(net: torch.nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())
