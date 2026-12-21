// Service worker : une WebSocket vers `snakebrain serve` (ws://127.0.0.1:<port>).
// Les pages ne peuvent pas joindre localhost (Local Network Access) ; l'extension, si.
let ws = null;
let wsUrl = null;
const waiting = new Map(); // id requête → port de l'onglet

async function serverUrl() {
  const { port } = await chrome.storage.local.get({ port: 8766 });
  return `ws://127.0.0.1:${port}`;
}

async function socket() {
  const url = await serverUrl();
  if (ws && wsUrl === url && ws.readyState <= 1) return ws;
  if (ws) ws.close();
  wsUrl = url;
  ws = new WebSocket(url);
  ws.onmessage = (e) => {
    const msg = JSON.parse(e.data);
    const port = waiting.get(msg.id);
    waiting.delete(msg.id);
    if (port) try { port.postMessage({ kind: "reply", msg }); } catch { /* onglet fermé */ }
  };
  const fail = () => {
    for (const [id, port] of waiting) {
      try {
        port.postMessage({ kind: "reply", msg: { type: "error", id, code: "server_unreachable",
          message: `serveur injoignable (${url}) — lance : snakebrain serve <modèle.snk>` } });
      } catch { /* onglet fermé */ }
    }
    waiting.clear();
    chrome.storage.local.set({ connected: false });
  };
  ws.onclose = fail;
  ws.onerror = fail;
  ws.onopen = () => chrome.storage.local.set({ connected: true });
  return ws;
}

chrome.runtime.onConnect.addListener((port) => {
  if (port.name !== "snakebrain") return;
  port.onMessage.addListener(async (m) => {
    if (m.kind !== "request") return;
    waiting.set(m.msg.id, port);
    const s = await socket();
    const sendNow = () => s.send(JSON.stringify(m.msg));
    if (s.readyState === 1) sendNow();
    else s.addEventListener("open", sendNow, { once: true });
  });
});

chrome.runtime.onMessage.addListener((m) => {
  if (m.kind !== "result") return;
  chrome.storage.local.get({ games: 0, wins: 0, best: 0 }, (s) => {
    chrome.storage.local.set({
      games: s.games + 1,
      wins: s.wins + (m.won ? 1 : 0),
      best: Math.max(s.best, m.score),
      last: `${m.won ? "victoire" : "perdu (" + m.why + ")"} — ${m.score} pommes`,
    });
  });
});
