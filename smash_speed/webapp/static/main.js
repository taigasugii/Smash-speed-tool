// 起動
"use strict";

(async () => {
  const s = await api.get("/api/state");
  App.state = s.state;
  App.remote = !!s.remote;
  App.run = s.run;
  if (App.remote) {
    // 離れた端末からは終了しない（ここから起動し直せないため）。代わりにログアウトを出す
    const q = $("#btn-quit");
    q.textContent = "ログアウト";
    q.onclick = async () => { await fetch("/logout", { method: "POST" }); location.href = "/login"; };
    document.body.classList.add("remote");
  }
  Task.resume();                   // 前に始めた処理がまだ動いていれば、様子を続けて出す
  App.landmarks = await api.get("/api/landmarks");
  const start = location.hash.replace("#", "");
  const first = App.views[start] ? start : "home";
  if (!App.state.video) return go(first);
  // 前回の動画を開き直す。長い動画では 10 秒ほどかかるので、その間も画面を出しておく
  App.opening = App.state.video;
  go(first);
  const r = await api.post("/api/video", { path: App.state.video, capture_fps: App.state.capture_fps })
    .catch(() => ({ ok: false, error: "アプリから返事がありませんでした" }));
  const waiting = !WITHOUT_VIDEO.includes(App.current);
  App.opening = null;
  if (r.ok) { App.meta = r.meta; App.calib = r.calib; App.state = r.state; }
  else toast(`前回の動画を開けませんでした（${r.error}）。ホームで動画を選び直してください。`, "bad");
  refreshNav();
  if (waiting) go(App.current);   // 待っていた画面を出す。動画のいらない画面を見ているときは、そのまま
})();
window.addEventListener("hashchange", () => { const v = location.hash.replace("#", ""); if (App.views[v] && v !== App.current) go(v); });
