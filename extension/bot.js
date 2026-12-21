// SnakeBrain — joue à Google Snake avec le modèle servi en local (`snakebrain serve`).
// Tourne dans le contexte de la page (world MAIN) : le jeu n'accepte que des touches
// avec `keyCode`, qu'un script isolé ne peut pas fabriquer. Le dialogue avec le modèle
// passe par relay.js (postMessage) puis le service worker (WebSocket).
(() => {
  "use strict";
  if (window.__snakeBrainBot) return;

  const TAG = "snakebrain-ext";
  const DIRS = {
    up: { dx: 0, dy: -1, key: "ArrowUp", code: 38 },
    right: { dx: 1, dy: 0, key: "ArrowRight", code: 39 },
    down: { dx: 0, dy: 1, key: "ArrowDown", code: 40 },
    left: { dx: -1, dy: 0, key: "ArrowLeft", code: 37 },
  };
  const START_LENGTH = 4; // Google Snake : serpent de 4 au départ, tête vers la droite
  const TRIGGER = 0.3; // décision quand les yeux ont parcouru 30 % de la case suivante
  const DEADLINE = 0.85; // au-delà, le jeu a déjà pris son virage : réponse ignorée
  const STALL_MS = 900; // tête immobile aussi longtemps en jeu : partie terminée
  const REPRESS_MS = 250; // le jeu ignore parfois la toute première touche : on la renvoie

  // ------------------------------------------------------------------ transport

  const pending = new Map();
  let nextId = 1;
  let testWs = null;

  function send(msg) {
    return new Promise((resolve) => {
      const id = nextId++;
      pending.set(id, resolve);
      const full = { ...msg, id };
      if (window.__SNAKEBRAIN_TEST_WS) {
        if (!testWs) {
          testWs = new WebSocket(window.__SNAKEBRAIN_TEST_WS);
          testWs.onmessage = (e) => onReply(JSON.parse(e.data));
          testWs.onopen = () => flushTest();
        }
        testQueue.push(full);
        flushTest();
      } else {
        window.postMessage({ [TAG]: "request", msg: full }, "*");
      }
    });
  }
  const testQueue = [];
  function flushTest() {
    if (testWs && testWs.readyState === 1) while (testQueue.length) testWs.send(JSON.stringify(testQueue.shift()));
  }
  function onReply(msg) {
    const resolve = pending.get(msg.id);
    if (resolve) {
      pending.delete(msg.id);
      resolve(msg);
    }
  }
  window.addEventListener("message", (e) => {
    if (e.source !== window || !e.data || !e.data[TAG]) return;
    const d = e.data;
    if (d[TAG] === "reply") onReply(d.msg);
    else if (d[TAG] === "config") {
      bot.autoRestart = !!d.autoRestart;
      setEnabled(!!d.enabled);
    }
  });

  // ------------------------------------------------------------------ lecture du canvas

  const isGreen = (r, g, b) => g > 195 && r > 145 && r < 185 && b < 100;
  const isBlue = (r, g, b) => b > 110 && b > r + 50 && b > g + 30;
  const isApple = (r, g, b) => r > 200 && g < 130 && b < 90;
  const isWhite = (r, g, b) => r > 235 && g > 235 && b > 235;

  function findCanvas() {
    let best = null;
    for (const c of document.querySelectorAll("canvas")) {
      const r = c.getBoundingClientRect();
      if (r.width < 150 || r.height < 150 || c.width < 150) continue;
      if (!best || c.width * c.height > best.width * best.height) best = c;
    }
    return best;
  }

  /** Plateau : bornes du damier vert et nombre de cases (alternances clair/foncé). */
  function detectBoard(px, W, H) {
    const at = (x, y) => (y * W + x) * 4;
    const green = (x, y) => {
      const i = at(x, y);
      return isGreen(px[i], px[i + 1], px[i + 2]);
    };
    let y0 = -1;
    for (let y = 0; y < H && y0 < 0; y++) for (let x = 0; x < W; x += 2) if (green(x, y)) { y0 = y; break; }
    if (y0 < 0) return null;
    let x0 = -1;
    for (let x = 0; x < W && x0 < 0; x++) for (let y = y0; y < H; y += 2) if (green(x, y)) { x0 = x; break; }
    const yl = y0 + 3, xl = x0 + 3;
    let x1 = x0, y1 = y0;
    for (let x = x0; x < W; x++) if (green(x, yl)) x1 = x;
    for (let y = y0; y < H; y++) if (green(xl, y)) y1 = y;
    const changes = (n, get) => {
      let last = null, k = 0;
      for (let t = 0; t < n; t++) {
        const i = get(t);
        if (!isGreen(px[i], px[i + 1], px[i + 2])) continue;
        const light = px[i] >= 167;
        if (last !== null && light !== last) k++;
        last = light;
      }
      return k;
    };
    const cols = changes(x1 - x0 + 1, (t) => at(x0 + t, yl)) + 1;
    const rows = changes(y1 - y0 + 1, (t) => at(xl, y0 + t)) + 1;
    const cell = (x1 - x0 + 1) / cols;
    if (cols < 5 || rows < 5 || Math.abs((y1 - y0 + 1) / rows - cell) > 2) return null;
    return { x0, y0, cols, rows, cell };
  }

  // ------------------------------------------------------------------ état du bot

  const bot = {
    enabled: false,
    phase: "idle", // idle → ready → run → over
    canvas: null,
    ctx: null,
    board: null,
    cells: [], // serpent logique, tête en premier
    dir: "right",
    apple: null,
    waiting: false,
    stillSince: 0,
    lastEye: null,
    lastMoveAt: 0,
    session: null,
    stats: { games: 0, wins: 0, best: 0, lastScore: null, late: 0, desync: 0 },
    status: "en attente",
    trace: [],
  };
  const T = (...a) => { bot.trace.push([Math.round(performance.now()), ...a].join(" ")); if (bot.trace.length > 400) bot.trace.shift(); };
  window.__snakeBrainBot = bot;

  function setEnabled(on) {
    bot.enabled = on;
    if (!on) {
      bot.phase = "idle";
      bot.status = "désactivé";
    } else if (bot.phase === "idle") bot.status = "en attente d'une partie";
    render();
  }

  function frame() {
    requestAnimationFrame(frame);
    if (!bot.enabled) return;
    bot.frames = (bot.frames || 0) + 1;
    try {
      bot.lastTick = bot.phase;
      tick(performance.now());
    } catch (err) {
      bot.status = "erreur : " + err.message;
      bot.phase = "idle";
      render();
    }
  }

  function readPixels() {
    if (!bot.canvas || !bot.canvas.isConnected) {
      bot.canvas = findCanvas();
      bot.ctx = bot.canvas && bot.canvas.getContext("2d", { willReadFrequently: true });
      bot.board = null;
    }
    if (!bot.ctx) return null;
    const { width: W, height: H } = bot.canvas;
    return { px: bot.ctx.getImageData(0, 0, W, H).data, W, H };
  }

  const center = (b, x, y) => [b.x0 + (x + 0.5) * b.cell, b.y0 + (y + 0.5) * b.cell];

  function pixel(img, X, Y) {
    const i = (Math.round(Y) * img.W + Math.round(X)) * 4;
    return [img.px[i], img.px[i + 1], img.px[i + 2]];
  }

  /** Centre des yeux (pixels blancs) autour d'un point, ou null. */
  function eyes(img, cx, cy, radius) {
    let n = 0, sx = 0, sy = 0;
    const x0 = Math.max(0, Math.floor(cx - radius)), x1 = Math.min(img.W - 1, Math.ceil(cx + radius));
    const y0 = Math.max(0, Math.floor(cy - radius)), y1 = Math.min(img.H - 1, Math.ceil(cy + radius));
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const i = (y * img.W + x) * 4;
        if (isWhite(img.px[i], img.px[i + 1], img.px[i + 2])) { n++; sx += x; sy += y; }
      }
    }
    return n >= 12 ? [sx / n, sy / n] : null;
  }

  function findApple(img, b, occupied) {
    for (let y = 0; y < b.rows; y++) {
      for (let x = 0; x < b.cols; x++) {
        if (occupied.has(x + "," + y)) continue;
        const [X, Y] = center(b, x, y);
        if (isApple(...pixel(img, X, Y))) return [x, y];
      }
    }
    return null;
  }

  // ------------------------------------------------------------------ boucle

  function tick(now) {
    const img = readPixels();
    if (!img) { bot.status = "jeu introuvable sur la page"; render(); return; }
    if (!bot.board) bot.board = detectBoard(img.px, img.W, img.H);
    const b = bot.board;
    if (!b) { bot.status = "plateau introuvable (paramètres par défaut ?)"; render(); return; }

    if (bot.phase === "idle" || bot.phase === "over") return waitForStart(img, b, now);
    if (bot.phase === "run") return follow(img, b, now);
  }

  const PLAY_LABELS = ["jouer", "play", "rejouer", "play again", "spielen", "jugar", "gioca"];
  function autoRestart(now) {
    if (!bot.autoRestart || now - bot.overAt < 1500 || now - (bot.clickedAt || 0) < 2000) return;
    for (const el of document.querySelectorAll("[role=button], button, div, span")) {
      const t = (el.textContent || "").trim().toLowerCase();
      if (!PLAY_LABELS.includes(t) || el.children.length > 2) continue;
      const r = el.getBoundingClientRect();
      if (r.width < 20 || r.height < 10 || getComputedStyle(el).visibility === "hidden") continue;
      bot.clickedAt = now;
      el.click();
      return;
    }
  }

  function waitForStart(img, b, now) {
    if (bot.phase === "over") autoRestart(now);
    const e = eyes(img, img.W / 2, img.H / 2, Math.max(img.W, img.H));
    if (!e) { bot.lastEye = null; bot.status = bot.phase === "over" ? bot.status : "en attente d'une partie"; return; }
    const moved = !bot.lastEye || Math.hypot(e[0] - bot.lastEye[0], e[1] - bot.lastEye[1]) > 1;
    bot.lastEye = e;
    if (moved) { bot.stillSince = now; return; }
    if (now - bot.stillSince < 300 || bot.waiting) return;
    // serpent immobile : début de partie (Google Snake attend une première touche)
    const hx = Math.floor((e[0] - b.x0) / b.cell), hy = Math.floor((e[1] - b.y0) / b.cell);
    // position de départ : serpent horizontal, tête à droite, 3 ou 4 centres bleus en tout
    let blue = 0, leftOk = hx >= 1;
    for (let y = 0; y < b.rows; y++) {
      for (let x = 0; x < b.cols; x++) {
        if (!isBlue(...pixel(img, ...center(b, x, y)))) continue;
        blue++;
        if (y !== hy || x > hx) leftOk = false;
      }
    }
    if (!leftOk || blue < 2 || blue > START_LENGTH) return; // pas la position de départ
    bot.cells = [];
    for (let k = 0; k < START_LENGTH && hx - k >= 0; k++) bot.cells.push([hx - k, hy]);
    bot.dir = "right";
    const occ = new Set(bot.cells.map((c) => c.join(",")));
    bot.apple = findApple(img, b, occ);
    T("start", bot.cells[0], "blue", blue, "apple", bot.apple);
    bot.phase = "starting";
    bot.status = `partie ${b.cols}×${b.rows} : départ`;
    startGame(b);
  }

  async function startGame(b) {
    bot.waiting = true;
    const name = "g" + Date.now();
    const r = await send({ type: "init", session: name, width: b.cols, height: b.rows });
    if (r.type !== "ready") return fail(r);
    bot.session = name;
    const a = await act();
    bot.waiting = false;
    if (!a) return;
    bot.dir = a.absolute;
    press(bot.dir);
    bot.phase = "run";
    bot.moving = false;
    bot.startEye = null;
    bot.lastPress = bot.lastMoveAt = performance.now();
    bot.lastEye = null;
    render();
  }

  function fail(r) {
    bot.waiting = false;
    bot.phase = "idle";
    bot.status = r && r.type === "error" ? `modèle : ${r.code} — ${r.message}` : "pas de réponse du modèle";
    render();
    return null;
  }

  async function act() {
    const state = { snake: bot.cells, food: bot.apple ? [bot.apple] : [], direction: bot.dir };
    const r = await send({ type: "act", session: bot.session, state });
    if (r.type !== "action") return fail(r);
    return r;
  }

  function press(dir) {
    const d = DIRS[dir];
    for (const type of ["keydown", "keyup"]) {
      const e = new KeyboardEvent(type, { key: d.key, code: d.key, bubbles: true, cancelable: true });
      Object.defineProperty(e, "keyCode", { get: () => d.code });
      Object.defineProperty(e, "which", { get: () => d.code });
      document.dispatchEvent(e);
    }
  }

  /** Fin de partie : le jeu assombrit tout le plateau (plus de damier vert vif). */
  function dimmed(img, b) {
    let green = 0, total = 0;
    for (let y = 0; y < b.rows; y += 2) {
      for (let x = 0; x < b.cols; x += 2) {
        total++;
        if (isGreen(...pixel(img, ...center(b, x, y)))) green++;
      }
    }
    return green < total * 0.15;
  }

  function follow(img, b, now) {
    if (dimmed(img, b)) return gameOver(now, deathCause(b));
    const [hx, hy] = bot.cells[0];
    const [cx, cy] = center(b, hx, hy);
    const e = eyes(img, cx, cy, b.cell * 1.6);
    // tête figée (yeux en croix à la mort : plus de blanc) : partie terminée
    if (bot.moving && now - bot.lastMoveAt > STALL_MS) return gameOver(now, deathCause(b));
    if (!e) return; // yeux masqués un instant (virage, clignement) : on attend
    if (!bot.startEye) bot.startEye = e;
    if (!bot.moving) {
      if (Math.hypot(e[0] - bot.startEye[0], e[1] - bot.startEye[1]) > 3) bot.moving = true;
      else {
        if (now - bot.lastPress > REPRESS_MS) { press(bot.dir); bot.lastPress = now; }
        bot.lastMoveAt = now;
        return;
      }
    }
    if (!bot.lastEye || Math.hypot(e[0] - bot.lastEye[0], e[1] - bot.lastEye[1]) > 0.5) bot.lastMoveAt = now;
    bot.lastEye = e;
    const d = DIRS[bot.dir];
    const progress = ((e[0] - cx) * d.dx + (e[1] - cy) * d.dy) / b.cell;
    if (bot.waiting || progress < TRIGGER) return;
    T("trigger", bot.cells[0], bot.dir, progress.toFixed(2));
    advance(img, b);
  }

  async function advance(img, b) {
    const d = DIRS[bot.dir];
    const head = [bot.cells[0][0] + d.dx, bot.cells[0][1] + d.dy];
    const ate = bot.apple && head[0] === bot.apple[0] && head[1] === bot.apple[1];
    bot.cells.unshift(head);
    if (ate) bot.apple = null;
    else bot.cells.pop();
    if (bot.cells.length === b.cols * b.rows) return gameOver(performance.now(), "victoire", true);
    if (head[0] < 0 || head[1] < 0 || head[0] >= b.cols || head[1] >= b.rows) return gameOver(performance.now(), "mur");
    checkSync(img, b);
    if (!bot.apple) {
      const occ = new Set(bot.cells.map((c) => c.join(",")));
      bot.apple = findApple(img, b, occ);
    }
    bot.waiting = true;
    const t0 = performance.now();
    const a = await act();
    bot.waiting = false;
    T("reply", head, "apple", bot.apple, "->", a && a.absolute, Math.round(performance.now() - t0) + "ms");
    if (!a || bot.phase !== "run") return;
    // trop tard ? le jeu a déjà continué tout droit : on reste cohérent avec lui
    const late = bot.lastEye && progressOf(bot.lastEye, b) > DEADLINE;
    if (late) bot.stats.late++;
    else if (a.absolute !== bot.dir) {
      bot.dir = a.absolute;
      press(bot.dir);
    }
    bot.status = `en jeu : ${bot.cells.length - START_LENGTH} pommes`;
    render();
  }

  function progressOf(e, b) {
    const [cx, cy] = center(b, ...bot.cells[0]);
    const d = DIRS[bot.dir];
    return ((e[0] - cx) * d.dx + (e[1] - cy) * d.dy) / b.cell;
  }

  /** Le serpent logique doit couvrir des cases bleues (hors tête et queue en mouvement). */
  function checkSync(img, b) {
    let bad = 0;
    for (let k = 1; k < bot.cells.length - 2; k++) {
      const [X, Y] = center(b, ...bot.cells[k]);
      if (!isBlue(...pixel(img, X, Y))) bad++;
    }
    if (bad > 2) {
      bot.stats.desync++;
      const miss = bot.cells.filter((c, k) => k > 0 && k < bot.cells.length - 2 && !isBlue(...pixel(img, ...center(b, ...c))));
      T("desync", bad, "head", bot.cells[0], "miss", miss.slice(0, 4).join(";"), "eye", bot.lastEye && bot.lastEye.map(Math.round));
    }
  }

  function deathCause(b) {
    const d = DIRS[bot.dir];
    const [x, y] = [bot.cells[0][0] + d.dx, bot.cells[0][1] + d.dy];
    if (x < 0 || y < 0 || x >= b.cols || y >= b.rows) return "mur";
    return bot.cells.some((c) => c[0] === x && c[1] === y) ? "s'est mordu" : "collision";
  }

  function gameOver(now, why, won = false) {
    T("over", why, bot.phase);
    if (bot.phase !== "run") return;
    if (!bot.moving) { bot.phase = "idle"; return; } // la partie n'avait pas démarré
    const score = bot.cells.length - START_LENGTH;
    const s = bot.stats;
    s.games++;
    if (won) s.wins++;
    s.lastScore = score;
    s.best = Math.max(s.best, score);
    bot.phase = "over";
    bot.overAt = now;
    bot.lastEye = null;
    bot.status = `${won ? "VICTOIRE" : "perdu (" + why + ")"} — ${score} pommes. Relance une partie.`;
    if (bot.session) send({ type: "close", session: bot.session });
    bot.session = null;
    window.postMessage({ [TAG]: "result", won, score, why }, "*");
    render();
  }

  // ------------------------------------------------------------------ affichage

  let box = null;
  function render() {
    if (!box) {
      box = document.createElement("div");
      box.style.cssText =
        "position:fixed;right:12px;bottom:12px;z-index:2147483647;font:13px/1.4 system-ui,sans-serif;" +
        "background:rgba(20,24,32,.88);color:#e8eaf0;padding:8px 12px;border-radius:8px;" +
        "box-shadow:0 2px 10px rgba(0,0,0,.3);pointer-events:none;max-width:340px";
      (document.body || document.documentElement).appendChild(box);
    }
    const s = bot.stats;
    box.style.display = bot.enabled ? "block" : "none";
    box.innerHTML =
      `<b style="color:#7aa2ff">SnakeBrain</b> — ${escapeHtml(bot.status)}<br>` +
      `parties ${s.games} · victoires ${s.wins} · record ${s.best} pommes` +
      (s.late ? ` · retards ${s.late}` : "") +
      (s.desync ? ` · <span style="color:#ff8a80">désync ${s.desync}</span>` : "");
  }
  const escapeHtml = (t) => String(t).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);

  window.postMessage({ [TAG]: "hello" }, "*");
  if (window.__SNAKEBRAIN_TEST_WS) setEnabled(true);
  requestAnimationFrame(frame);
})();
