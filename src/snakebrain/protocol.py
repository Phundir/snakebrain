"""Protocole JSON du modèle (stdio ou WebSocket) : un message par ligne / par frame.

→ {"type": "describe"} | {"type": "init", "session", "width", "height"}
  | {"type": "act", "session", "state", "greedy"?} | {"type": "close", "session"}
Chaque requête peut porter un `id`, renvoyé tel quel. Une erreur de requête répond
{"type": "error", "code", "message"} et n'arrête jamais le serveur.
"""

import asyncio
import json
import sys
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from snakebrain.errors import SnakeBrainError
from snakebrain.model.brain import Session, SnakeBrain


class _Req(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: Any = None


class DescribeReq(_Req):
    type: Literal["describe"]


class InitReq(_Req):
    type: Literal["init"]
    session: str
    width: int
    height: int
    options: dict[str, Any] = Field(default_factory=dict)


class ActReq(_Req):
    type: Literal["act"]
    session: str
    state: dict[str, Any]
    greedy: bool = True


class CloseReq(_Req):
    type: Literal["close"]
    session: str


REQUESTS: dict[str, type[_Req]] = {
    "describe": DescribeReq,
    "init": InitReq,
    "act": ActReq,
    "close": CloseReq,
}


class Handler:
    """Sessions d'un client (une connexion WebSocket, ou le processus stdio)."""

    def __init__(self, brain: SnakeBrain) -> None:
        self.brain = brain
        self.sessions: dict[str, Session] = {}

    def handle_text(self, text: str) -> dict[str, Any]:
        try:
            msg = json.loads(text)
        except json.JSONDecodeError as e:
            return _error(None, "bad_request", f"JSON invalide : {e.msg}")
        return self.handle(msg)

    def handle(self, msg: object) -> dict[str, Any]:
        rid = msg.get("id") if isinstance(msg, dict) else None
        try:
            if not isinstance(msg, dict) or msg.get("type") not in REQUESTS:
                raise SnakeBrainError("bad_request", "champ `type` absent ou inconnu")
            try:
                req = REQUESTS[msg["type"]].model_validate(msg)
            except ValidationError as e:
                first = e.errors()[0]
                where = ".".join(str(p) for p in first["loc"])
                raise SnakeBrainError("bad_request", f"{where} : {first['msg']}") from e
            return self._dispatch(req)
        except SnakeBrainError as e:
            return _error(rid, e.code, e.message)

    def _dispatch(self, req: _Req) -> dict[str, Any]:
        if isinstance(req, DescribeReq):
            return {"type": "manifest", "id": req.id, "manifest": self.brain.describe()}
        if isinstance(req, InitReq):
            self.sessions[req.session] = self.brain.init(req.width, req.height, **req.options)
            return {"type": "ready", "id": req.id, "session": req.session}
        if isinstance(req, ActReq):
            session = self._session(req.session)
            result = session.act(req.state, greedy=req.greedy)
            return {"type": "action", "id": req.id, "session": req.session, **result}
        if isinstance(req, CloseReq):
            self._session(req.session).close()
            del self.sessions[req.session]
            return {"type": "closed", "id": req.id, "session": req.session}
        raise SnakeBrainError("bad_request", "requête inconnue")

    def _session(self, name: str) -> Session:
        s = self.sessions.get(name)
        if s is None:
            raise SnakeBrainError("unknown_session", f"session inconnue : {name}")
        return s


def _error(rid: object, code: str, message: str) -> dict[str, Any]:
    return {"type": "error", "id": rid, "code": code, "message": message}


def _dump(obj: dict[str, Any]) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def serve_stdio(brain: SnakeBrain) -> None:
    handler = Handler(brain)
    for line in sys.stdin:
        if line.strip():
            sys.stdout.write(_dump(handler.handle_text(line)) + "\n")
            sys.stdout.flush()


def serve_ws(brain: SnakeBrain, host: str, port: int) -> None:
    import websockets
    from websockets.asyncio.server import ServerConnection, serve

    async def client(ws: ServerConnection) -> None:
        handler = Handler(brain)
        peer = ws.remote_address
        print(f"client connecté : {peer}", flush=True)
        try:
            async for text in ws:
                raw = text if isinstance(text, str) else text.decode("utf-8", "replace")
                await ws.send(_dump(handler.handle_text(raw)))
        except websockets.ConnectionClosed:
            pass
        print(f"client déconnecté : {peer}", flush=True)

    async def main() -> None:
        async with serve(client, host, port, max_size=2**20) as server:
            print(f"SnakeBrain prêt sur ws://{host}:{port}  (Ctrl+C pour arrêter)", flush=True)
            await server.serve_forever()

    asyncio.run(main())
