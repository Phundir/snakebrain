// Relais (monde isolé) : page (bot.js) ⇄ service worker (WebSocket vers le modèle).
(() => {
  const TAG = "snakebrain-ext";
  let port = null;

  function connect() {
    port = chrome.runtime.connect({ name: "snakebrain" });
    port.onMessage.addListener((m) => {
      if (m.kind === "reply") window.postMessage({ [TAG]: "reply", msg: m.msg }, "*");
    });
    port.onDisconnect.addListener(() => { port = null; });
  }

  window.addEventListener("message", (e) => {
    if (e.source !== window || !e.data || !e.data[TAG]) return;
    const d = e.data;
    if (d[TAG] === "request") {
      if (!port) connect();
      port.postMessage({ kind: "request", msg: d.msg });
    } else if (d[TAG] === "result") {
      chrome.runtime.sendMessage({ kind: "result", won: d.won, score: d.score, why: d.why });
    } else if (d[TAG] === "hello") {
      sendConfig();
    }
  });

  function sendConfig() {
    chrome.storage.local.get({ enabled: true, autoRestart: false }, (cfg) => {
      window.postMessage({ [TAG]: "config", enabled: cfg.enabled, autoRestart: cfg.autoRestart }, "*");
    });
  }
  chrome.storage.onChanged.addListener(sendConfig);
  sendConfig();
})();
