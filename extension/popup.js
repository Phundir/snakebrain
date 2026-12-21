const $ = (id) => document.getElementById(id);

function refresh() {
  chrome.storage.local.get(
    { enabled: true, autoRestart: false, port: 8766, connected: false, games: 0, wins: 0, best: 0, last: "" },
    (s) => {
      $("enabled").checked = s.enabled;
      $("auto").checked = s.autoRestart;
      $("port").value = s.port;
      $("dot").style.background = s.connected ? "#4caf50" : "#9e9e9e";
      $("conn").textContent = s.connected ? "connecté au modèle" : "pas encore connecté";
      const rate = s.games ? ` (${Math.round((100 * s.wins) / s.games)} %)` : "";
      $("stats").textContent = `${s.games} parties · ${s.wins} victoires${rate} · record ${s.best} pommes`;
      $("last").textContent = s.last ? `dernière : ${s.last}` : "";
    },
  );
}

$("enabled").addEventListener("change", (e) => chrome.storage.local.set({ enabled: e.target.checked }));
$("auto").addEventListener("change", (e) => chrome.storage.local.set({ autoRestart: e.target.checked }));
$("port").addEventListener("change", (e) => chrome.storage.local.set({ port: Number(e.target.value) || 8766 }));
$("reset").addEventListener("click", () => chrome.storage.local.set({ games: 0, wins: 0, best: 0, last: "" }));
chrome.storage.onChanged.addListener(refresh);
refresh();
