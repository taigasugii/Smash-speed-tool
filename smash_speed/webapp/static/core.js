// 共通：API・状態・画面の切り替え・通知・処理パネル
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const h = (html) => { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; };
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(+v)) ? "—" : (+v).toFixed(d);
const fileUrl = (p) => "/file?path=" + encodeURIComponent(p) + "&t=" + Date.now();

const api = {
  /** アプリに聞く。つながらなければ、押しても何も起きないように見えないよう、すぐに帯を出す。 */
  async ask(url, opts) {
    let r;
    try { r = await fetch(url, opts); } catch (e) { offline(true); throw e; }
    offline(false);
    return r.json();
  },
  get(url) { return this.ask(url); },
  async post(url, data = {}) {
    const headers = { "Content-Type": "application/json" };
    if (App.meta) headers["X-Video"] = encodeURIComponent(App.meta.path);   // 別の画面で動画が変わっていたら、サーバーが断る
    const r = await this.ask(url, { method: "POST", headers, body: JSON.stringify(data) });
    if (r.video_changed) videoChanged(r.video_changed);
    return r;
  },
};

/** できたファイル・フォルダを開く。スマホなどからは、ファイルは新しいタブで見て、フォルダは開けないと伝える。 */
async function openPath(p) {
  if (!App.remote) {
    const r = await api.post("/api/open", { path: p });
    if (!r.ok) toast(r.error, "bad");
    return;
  }
  const name = p.split(/[\\/]/).pop();
  if (!/\.\w{2,4}$/.test(name)) return toast(`デスクトップの「${name}」フォルダに入れました`, "ok");
  if (!window.open(fileUrl(p), "_blank")) toast(`できました（デスクトップの保存先の「${name}」）`, "ok");
}

/** 画面の表を、Excel でそのまま開ける CSV にして保存する。 */
function saveCsv(name, rows) {
  const q = (v) => { const s = v == null ? "" : String(v); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  const url = URL.createObjectURL(new Blob(["\ufeff" + rows.map((r) => r.map(q).join(",")).join("\r\n") + "\r\n"], { type: "text/csv" }));
  const a = document.body.appendChild(h(`<a class="hidden" download="${esc(name)}" href="${url}"></a>`));
  a.click();
  setTimeout(() => { a.remove(); URL.revokeObjectURL(url); }, 1000);
}

// アプリ全体の状態（サーバーにも保存される）
const App = {
  state: {},
  meta: null,        // 開いている動画
  calib: null,       // 読み込んだキャリブレーションの情報
  landmarks: null,   // ランドマークとコートの線分
  current: "home",
  views: {},
  opening: null,     // 起動したときに開き直している動画（開き終わると null）
  remote: false,     // この PC 以外の端末（スマホなど）から使っている
  run: null,         // つながっているアプリの印（アプリを開き直すと変わる）
  async save(patch) { 
    Object.assign(this.state, patch);
    const r = await api.post("/api/state", patch), gone = r.forgot || {};
    if (Object.keys(gone).length) {
      Object.assign(this.state, gone);
      toast("別のスマッシュを選んだので、打つ人と着地点は手順 3 で決め直してください");
    }
    refreshNav();
  },
};

/** 別のタブ・別の端末で動画が変わったことを上の帯に出し、どちらの動画で続けるかを選んでもらう。同じ動画に戻っていたら消す。 */
function videoChanged(path) {
  const bar = $("#video-changed");
  const changed = !!(path && App.meta && path !== App.meta.path);
  bar.classList.toggle("hidden", !changed);
  if (!changed || bar.dataset.path === path) return;
  const name = (p) => p.split(/[\\/]/).pop();
  bar.dataset.path = path;
  bar.innerHTML = `<span>別の画面で、動画が「${esc(name(path))}」に変わりました。この画面は前の動画のままなので、保存も解析もできません。</span>
    <button class="btn sm" id="vc-new">「${esc(name(path))}」に切り替える</button>
    <button class="btn sm" id="vc-old">「${esc(name(App.meta.path))}」に戻す</button>`;
  $("#vc-new", bar).onclick = () => location.reload();
  $("#vc-old", bar).onclick = async () => {
    const r = await api.post("/api/video", { path: App.meta.path, capture_fps: App.state.capture_fps });
    if (!r.ok) return toast(r.error, "bad");
    location.reload();
  };
}

/** アプリにつながらないときの帯。 */
function offline(on) { const o = $("#offline"); if (o) o.classList.toggle("hidden", !on); }

/** アプリが開き直されていたら、前からのこの画面を読み込み直してもらう（書きかけが消えないよう、勝手には読み込み直さない）。 */
function reopened(run) {
  const bar = $("#reopened");
  if (!run || !App.run || run === App.run || !bar.classList.contains("hidden")) return;
  bar.innerHTML = `<span>アプリが開き直されました。この画面は前のままなので、読み込み直してから続けてください。</span><button class="btn sm">読み込み直す</button>`;
  $("button", bar).onclick = () => location.reload();
  bar.classList.remove("hidden");
}

function toast(msg, kind = "") {
  if (kind === "bad" && Task.stopping) { msg = "中止しました"; kind = ""; }     // 自分で止めたのは失敗ではない
  const t = h(`<div class="toast ${kind}">${esc(msg)}</div>`);
  document.body.appendChild(t);
  setTimeout(() => t.remove(), kind === "bad" ? 6000 : 3500);
}

// ---------------- 画面（左のメニュー） ----------------
const NAV = [
  { group: "はじめに" },
  { id: "home", num: "⌂", label: "ホーム", sub: "使い方と動画の選択" },
  { group: "動画全体を調べる" },
  { id: "drill", num: "⇄", label: "基礎打ちの解析", sub: "打った数・テンポ・続いた本数" },
  { id: "fastest", num: "★", label: "いちばん速いスマッシュ", sub: "動画の中のスマッシュを速い順に" },
  { id: "shots", num: "▤", label: "ショットの一覧", sub: "すべての球の種類と速さ" },
  { id: "queue", num: "⇶", label: "まとめて解析", sub: "新しい動画を順に解析" },
  { id: "form", num: "人", label: "フォームを比べる", sub: "横から撮ったスイング" },
  { group: "スマッシュ 1 本を詳しく測る" },
  { id: "clip", num: 1, label: "スマッシュを選ぶ", sub: "動画の中の区間" },
  { id: "calib", num: 2, label: "コートを合わせる", sub: "画面の位置を実際の距離に" },
  { id: "plane", num: 3, label: "打つ人と着地点", sub: "シャトルが飛ぶ面" },
  { id: "analyze", num: 4, label: "解析する", sub: "設定を確認して実行" },
  { id: "result", num: 5, label: "結果", sub: "初速・平均速度" },
  { group: "記録と設定" },
  { id: "list", num: "≡", label: "結果の一覧", sub: "これまでの解析" },
  { id: "history", num: "↗", label: "記録の推移", sub: "日ごとの速さ・練習の月ごと" },
  { id: "settings", num: "⚙", label: "設定", sub: "出力先・詳細設定" },
  { group: "開発用（ふだんは使いません）" },
  { id: "posejoints", num: "✎", label: "関節・打点を付ける", sub: "フォームの答え合わせ用" },
  { id: "tools", num: "⚗", label: "研究ツール", sub: "ラベル付け・検証など" },
  { id: "agent", num: "🤖", label: "開発エージェント", sub: "自動で機能を増やす" },
];

const ONE_SMASH_MAX_S = 20;      // 「スマッシュ 1 本」の区間の上限（server.py と同じ値）
function stepDone(id) {
  const s = App.state;
  switch (id) {
    case "clip": return s.start != null && s.end != null && +s.end > +s.start && s.end - s.start <= ONE_SMASH_MAX_S;
    case "calib": return !!(App.calib && !App.calib.error);
    case "plane": return !!(s.hitter && s.landing);
    case "analyze": case "result": return !!s.last_result_ok;
    default: return false;
  }
}

function refreshNav() {
  const nav = $("#nav");
  nav.innerHTML = "";
  for (const n of NAV) {
    if (n.group) { nav.appendChild(h(`<div class="group">${n.group}</div>`)); continue; }
    const done = stepDone(n.id);
    const b = h(`<button class="${App.current === n.id ? "active" : ""} ${done ? "done" : ""}">
      <span class="num">${done ? "✓" : n.num}</span><span>${n.label}<span class="sub">${n.sub}</span></span></button>`);
    b.onclick = () => go(n.id);
    nav.appendChild(b);
  }
  $("#foot-video").textContent = App.meta ? `動画：${App.meta.name}` : "動画：未選択";
}

// 前回の動画を開き直している間も使える画面
const WITHOUT_VIDEO = ["queue", "list", "history", "agent", "settings"];

const VIDEO_WARN_VIEWS = ["home", "clip", "drill", "shots", "fastest"];   // 動画そのものの注意を上に出す画面

/**
 * 解析が知らせる動画の注意（途中で切れている・スロー動画らしい・カメラが動いたなど）を、画面の上の方に出す帯。なければ null。
 * 処理の途中の「[注意]」はログにしか出ないので、使う人に関わるものはここで見せる。
 */
function warnBox(list) {
  const ws = [...new Set((list || []).filter(Boolean))].map((w) => w.replace("（コマンドでは --capture-fps）", "").replace("を指定しないと", "を入れないと"));
  if (!ws.length) return null;
  const fps = ws.some((w) => /撮影 fps|1 秒のコマ数/.test(w));
  const box = h(`<div class="callout warn" style="margin-bottom:16px">${ws.map((w) => `<div><b>注意</b>：${esc(w)}</div>`).join("")}${
    fps ? '<button class="btn sm" style="margin-top:8px">撮影 fps を入れる</button>' : ""}</div>`);
  if (fps) $("button", box).onclick = async () => { await go("home"); const f = $("#cfps"); if (f) { f.scrollIntoView({ block: "center" }); f.focus(); } };
  return box;
}

async function go(id, opts = {}) {
  const prev = App.views[App.current];
  if (prev && prev.leave) prev.leave();
  // 同じ画面を出し直すとき（絞り込み・並べかえなど）は、見ていた所を動かさない
  const boxes = [$("#content"), document.scrollingElement];
  const at = id === App.current ? boxes.map((b) => b.scrollTop) : [0, 0];
  App.current = id;
  const v = App.views[id];
  // 画面ごとに入れ物を作り直す（前の画面の読み込みが後から終わっても、今の画面に混ざらない）
  const content = h(`<div class="page"></div>`);
  $("#content").replaceChildren(content);
  $("#top-actions").innerHTML = "";
  $("#page-loading").classList.add("hidden");
  $("#page-title").textContent = v.title;
  $("#page-crumb").textContent = v.crumb ? v.crumb() : "";
  refreshNav();
  // メニューの下（狭い画面では横）に隠れた項目を選んだときは、見える所まで動かす
  const act = $("#nav button.active"), nav = $("#nav");
  if (act && nav.scrollWidth > nav.clientWidth) nav.scrollLeft = act.offsetLeft - nav.offsetLeft - 12;
  else if (act) {
    const a = act.getBoundingClientRect(), b = nav.getBoundingClientRect();
    if (a.bottom > b.bottom) nav.scrollTop += a.bottom - b.bottom + 12;
    else if (a.top < b.top) nav.scrollTop -= b.top - a.top + 12;
  }
  if (App.opening && !WITHOUT_VIDEO.includes(id)) {
    content.appendChild(h(`<div class="card"><h2>前回の動画を開いています…</h2>
      <p class="desc" style="margin:0">${esc(App.opening.split(/[\\/]/).pop())}　長い動画では 10 秒ほどかかります。開き終わると、この画面が出ます。</p></div>`));
    return;
  }
  const vw = App.meta && VIDEO_WARN_VIEWS.includes(id) && warnBox(App.meta.warnings);
  if (vw) content.appendChild(vw);
  // 中身が出るまで少しかかるときは、読み込んでいることを上に出す
  const slow = setTimeout(() => content.isConnected && $("#page-loading").classList.remove("hidden"), 400);
  try {
    await v.render(content, opts);
  } catch (e) {
    console.error(e);
    if (!content.isConnected) return;   // 読み込みの途中で、別の画面へ移った
    const c = h(`<div class="card"><h2>この画面を開けませんでした</h2>
      <p class="desc">アプリが動いているかを確かめて、もう一度開いてください。繰り返すときは、アプリを開き直してください。</p>
      <p class="muted small mono" style="word-break:break-all">${esc(e.message || e)}</p><button class="btn primary">もう一度開く</button></div>`);
    $("button", c).onclick = () => go(id, opts);
    content.innerHTML = "";
    content.appendChild(c);
  } finally {
    clearTimeout(slow);
    if (content.isConnected) {
      $("#page-loading").classList.add("hidden");
      const back = () => boxes.forEach((b, i) => { b.scrollTop = at[i]; });
      back();
      // 図が後から出て高さが変わる分も合わせる（その前に自分で画面を動かしたら、もう触らない）
      if (at.some((y) => y > 0)) {
        let moved = false;
        for (const ev of ["wheel", "touchstart", "mousedown", "keydown"]) addEventListener(ev, () => { moved = true; }, { once: true, passive: true });
        $$("img", content).filter((x) => !x.complete).forEach((x) => x.addEventListener("load", () => {
          requestAnimationFrame(() => { if (content.isConnected && !moved) back(); });
        }, { once: true }));
      }
    }
  }
}

/** 列の多い表を、スマホでは 1 行ずつ縦に並べる。見出しの言葉を、値の前に付ける。 */
function stackOnPhone(table) {
  table.classList.add("stack-sm");
  const heads = $$("thead th", table).map((x) => x.textContent.trim());
  $$("tbody tr", table).forEach((tr) => [...tr.children].forEach((td, i) => {
    if (heads[i] && td.colSpan === 1 && !td.dataset.l) td.dataset.l = heads[i];
  }));
}

/** かかる時間の目安の言葉（分）。 */
function minutesText(m) {
  if (m < 1.5) return "約 1 分";
  if (m < 60) return `約 ${m < 10 ? Math.round(m) : Math.round(m / 5) * 5} 分`;
  const t = Math.round(m / 10) * 10;
  return `約 ${Math.floor(t / 60)} 時間${t % 60 ? ` ${t % 60} 分` : ""}`;
}

/** 長い表は、はじめの n 行だけ出して「残りを出す」を付ける。``view.unfold`` に、開いた表を覚えておく。 */
function foldRows(table, view, key, n = 20) {
  const rest = $$("tbody tr", table).slice(n);
  view.unfold = view.unfold || {};
  if (rest.length < 5 || view.unfold[key]) return;   // 残りが数行なら、はじめから全部出す
  rest.forEach((tr) => tr.classList.add("hidden"));
  const b = h(`<div class="row" style="justify-content:center;margin-top:10px"><button class="btn">残り ${rest.length} 件を出す</button></div>`);
  $("button", b).onclick = () => { view.unfold[key] = true; rest.forEach((tr) => tr.classList.remove("hidden")); b.remove(); };
  table.parentElement.after(b);
}

/** コート合わせの注意書きを、点の名前と画面の言葉に直す（ファイルには計算の言葉で残っている）。 */
function calibWarnText(w) {
  const label = (n) => {
    const lm = ((App.landmarks || {}).landmarks || []).find((x) => x.name === n);
    return lm ? Court.describe(lm, ((App.calib || {}).view || {}).theta || 0).title : n;
  };
  let m = /^(\w+): (再投影誤差|ネットの上の端の線からのずれ) ([\d.]+) px（/.exec(w);
  if (m) return `「${label(m[1])}」のずれが ${m[3]} px と大きめです。点の位置を確かめてください。`;
  m = /^(\w+): 再投影誤差 ([\d.]+) px。ほかの点と合わない/.exec(w);
  if (m) return `「${label(m[1])}」はほかの点と合わないので使っていません（ずれ ${m[2]} px）。`;
  if (w.startsWith("全点が同一平面上")) return "床の点しかありません。ネットの支柱の上の端など、高い所の点を足すと正確になります。";
  if (w.startsWith("点が5点以下")) return "点が 5 つ以下です。ずれが小さく見えても、合っていないことがあります。";
  if (w.startsWith("点が少ないため k1")) return "点が少ないので、レンズのゆがみは補正していません。";
  if (w.startsWith("内部パラメータを固定")) return "ネットの上の端の点は使っていません。";
  return w;
}

/** 保存済みのコート合わせの注意書きの並び。「ずれが大きめ」は点の数だけ出るので、大きい順に 3 つまでを 1 行にまとめる。 */
function calibWarnList(ws) {
  const big = [], rest = [];
  for (const t of ws.map(calibWarnText)) {
    const m = /^(「.+」)のずれが ([\d.]+) px と大きめです/.exec(t);
    if (m) big.push([m[1], +m[2], t]); else rest.push(t);
  }
  if (big.length < 2) return [...rest, ...big.map((x) => x[2])];
  big.sort((a, b) => b[1] - a[1]);
  const top = big.slice(0, 3).map(([n, px]) => `${n}（${px.toFixed(1)} px）`).join("・");
  return [...rest, `ずれが大きめの点が ${big.length} 個あります：${top}${big.length > 3 ? ` など` : ""}。「重ねて確認する」で線が合っていれば、このまま使えます。合っていなければ「点を直す」で、ずれの大きい点から直してください。`];
}

function requireVideo(container) {
  if (App.meta) return true;
  container.appendChild(h(`<div class="card"><h2>まず動画を開いてください</h2>
    <p class="desc">ホームで解析したい動画を選ぶと、この画面が使えるようになります。</p>
    <button class="btn primary" onclick="go('home')">ホームへ</button></div>`));
  return false;
}

/** 練習させたモデルでシャトルを探すかを選ぶ所。動かせる PC だけに出し、動かせるようにできるときは、その手順を出す。 */
function modelChoice(r) {
  return r.model ? `<label class="row small" style="gap:6px;margin-top:6px" title="バドミントンの動画で練習させたシャトルの見つけ方です。打った瞬間の見落としと、ほかの物をシャトルと間違えることが減ります">
      <input type="checkbox" id="model" ${App.state.use_model === false ? "" : "checked"}> 練習させた見つけ方でシャトルを探す（おすすめ。${r.gpu ? "時間は少し長くかかります" : "この PC では GPU を使えないので、時間が何倍も長くかかります"}。印を外すと、ふつうの見つけ方で探します）</label>`
    : modelHint(r.model_hint);
}
/** 練習させた見つけ方を、まだ動かせない PC で出す文。手順は設定をする人向けなので、開いたときだけ見せる。 */
function modelHint(hint) {
  return hint ? `<div class="muted small" id="modelhint" style="margin-top:6px">この PC では、ふつうの見つけ方でシャトルを探します。
      <details style="display:inline-block"><summary>練習させた見つけ方も使えるようにするには</summary>${esc(hint)}</details></div>` : "";
}
/** modelChoice の印が変わるたび（と最初に）show(選んでいるか) を呼ぶ。選んだものは、次に開いたときも同じにする。 */
function bindModelChoice(card, show) {
  const box = $("#model", card), on = () => !!(box && box.checked);
  if (box) box.onchange = () => { App.save({ use_model: box.checked }); show(on()); };
  show(on());
  return on;
}

function requireCalib(container) {
  if (App.calib && !App.calib.error) return true;
  container.appendChild(h(`<div class="card"><h2>先にコートを合わせてください</h2>
    <p class="desc">画面上の位置を実際の距離（メートル）に直すために、手順 2 の「コートを合わせる」が必要です。</p>
    <button class="btn primary">コートを合わせる →</button></div>`));
  $("button.primary", container).onclick = () => calibFor(App.current);
  return false;
}

/** コート合わせへ行く。済んだら（「次へ」で）、もとの目的の画面 view に戻る。null なら、スマッシュ 1 本の手順 3 へ進む。 */
function calibFor(view) {
  App.afterCalib = view && App.meta ? { view, video: App.meta.path } : null;
  go("calib");
}
function calibDone(otherwise = "plane") {
  const a = App.afterCalib;
  App.afterCalib = null;
  go(a && App.meta && a.video === App.meta.path ? a.view : otherwise);
}

// ---------------- 処理パネル（下） ----------------
// 結果を出す画面（作りかけの入力がないので、別の画面で始めた処理が終わったら出し直す）
const SHOWS_RESULTS = ["home", "drill", "shots", "queue", "list", "fastest", "result"];

const Task = {
  id: null, n: 0, video: null, timer: null, onDone: null, running: false, polling: false, stopping: false,
  async start(kind, data = {}, onDone = null, title = "") {
    if (this.starting) return false;                  // 始まるまでの間に、もう一度押された
    this.starting = true;
    // PC がこんでいると、始まるまで数十秒かかることがある。押せていないように見えないようにする
    const note = h('<div class="toast">始めています。このままお待ちください…</div>');
    const slow = setTimeout(() => document.body.appendChild(note), 1000);
    let r;
    try { r = await api.post(`/api/run/${kind}`, data); } finally { clearTimeout(slow); note.remove(); this.starting = false; }
    if (!r.ok) { toast(r.error, "bad"); return false; }
    this.watch(r.task, title, onDone);
    return true;
  },
  /**
   * 処理が終わったときに、結果の画面 ``view`` を出す。始めたときの画面 ``from`` を見ていなければ、見ている画面は変えず、下の帯に行くボタンを出す
   * （長い解析の間にほかの作業をしていて、書きかけの画面が急に消えないように）。``spot`` を渡すと、そのボタンで移ったときに、画面のその場所を出す。
   */
  finished(okk, view, from = view, spot = "") {
    const same = !this.video || !App.meta || App.meta.path === this.video;
    const v = App.views[App.current];
    if (App.current === from && same && !(v.unsaved && v.unsaved())) return go(view);     // 決める前の位置などがあれば、消さない
    if (!okk) return;
    const b = $("#task-open"), video = this.video;
    b.onclick = async () => {
      b.classList.add("hidden");
      if (video && App.meta && App.meta.path !== video && !(await openVideo(video))) return;
      await go(view);
      const e = spot && App.current === view && $(spot);
      if (e) e.scrollIntoView({ block: "center" });
    };
    b.classList.remove("hidden");
  },
  /** 動いている処理の様子を、下の帯に出し続ける。 */
  watch(id, title, onDone) {
    this.video = App.meta ? App.meta.path : null;     // この処理を始めたときの動画
    $("#task-open").classList.add("hidden");
    this.id = id; this.n = 0; this.onDone = onDone; this.running = true;
    const bar = $("#taskbar");
    bar.classList.remove("hidden", "done", "failed", "known");
    $("#task-title").textContent = title || "処理中…";
    $("#task-status").textContent = "実行中";
    $("#task-time").textContent = "";
    $("#task-log").textContent = "";
    $("#task-why").classList.add("hidden");
    $("#task-cancel").classList.remove("hidden");
    $("#task-cancel").disabled = false;
    this.pageTitle("⏳ ");
    clearInterval(this.timer);
    this.timer = setInterval(() => this.poll(), 500);
  },
  /** 画面を開き直したとき・別の端末や別のタブで始めたときに、動いている処理の様子を続けて出す。 */
  async resume() {
    if (this.running) return;
    const r = await api.get("/api/task");
    if (!r.task || this.running) return;
    this.watch(r.task.id, r.task.title, (okk, id, status) => {
      if (status === "cancelled") toast(`「${r.task.title}」を中止しました`);
      else toast(okk ? `「${r.task.title}」が終わりました` : `「${r.task.title}」はうまくいきませんでした（理由は画面の下に出ています）`, okk ? "ok" : "bad");
      if (SHOWS_RESULTS.includes(App.current)) go(App.current);
    });
  },
  /** ほかのタブを見ていても、動いているか・終わったかが分かるように、タブの名前に印を付ける。 */
  pageTitle(mark) { document.title = mark + document.title.replace(/^[⏳✓✕] /u, ""); },
  /** 「3/10 本目」と、始めてからの時間、残りの目安。 */
  timeText(r) {
    const s = Math.floor(r.elapsed_s || 0), m = Math.floor(s / 60);
    const t = m >= 60 ? `${Math.floor(m / 60)} 時間 ${m % 60} 分` : m ? `${m} 分 ${s % 60} 秒` : `${s} 秒`;
    // 目安より長くかかっているときは、残りを出さない
    return (r.n_items > 1 && r.item ? `${r.item}/${r.n_items} 本目・` : "") + t + (r.left_s >= 60 ? `・あと ${minutesText(r.left_s / 60)}` : "");
  },
  /** 残りの目安があれば、棒の長さを進んだ割合にする。ないとき・目安より長くかかっているときは、動き続ける棒にする。 */
  bar(r) {
    const known = r.left_s > 0 && r.elapsed_s >= 0;
    $("#taskbar").classList.toggle("known", known);
    if (known) $("#taskbar .prog").style.setProperty("--p", `${Math.max(2, 100 * r.elapsed_s / (r.elapsed_s + r.left_s)).toFixed(1)}%`);
  },
  async poll() {
    if (this.polling) return;     // 返事が遅いときに重ねて聞くと、同じログが 2 回出る
    this.polling = true;
    const id = this.id;
    let r;
    try { r = await api.get(`/api/task/${id}?since=${this.n}`); } catch (e) { return; } finally { this.polling = false; }
    if (id !== this.id) return;
    if (!r.ok) {                  // アプリが開き直されて、処理の記録がなくなった
      clearInterval(this.timer);
      this.running = false; this.onDone = null;
      this.pageTitle("");
      $("#taskbar").classList.add("failed");
      $("#task-status").textContent = "アプリが開き直されたため、続きの様子が分かりません。結果の画面を開いて確かめてください";
      $("#task-cancel").classList.add("hidden");
      return;
    }
    this.n = r.n;
    $("#task-time").textContent = this.timeText(r);
    this.bar(r);
    if (r.lines.length) {
      const pre = $("#task-log");
      pre.append(document.createTextNode(r.lines.join("\n") + "\n"));
      while (pre.childNodes.length > 2000) pre.firstChild.remove();      // 何時間も続く解析で、画面が重くならないように
      pre.scrollTop = pre.scrollHeight;
      // 途中の「[注意]」は計算のくわしいメモなので、今の段階の代わりに出さない（ログと結果の画面で読める）
      const last = r.lines.filter((l) => l.trim() && !l.startsWith("$") && !(r.status === "running" && l.trim().startsWith("[注意]"))).pop();
      if (last) $("#task-status").textContent = last.replace(/^\[進行\] /, "").slice(0, 90);
    }
    if (r.status !== "running") {
      clearInterval(this.timer);
      this.running = false;
      this.pageTitle(r.status === "done" ? "✓ " : "✕ ");
      const bar = $("#taskbar");
      bar.classList.add(r.status === "done" ? "done" : "failed");
      $("#task-title").textContent = (r.status === "done" ? "✓ " : "✕ ") + r.title;
      $("#task-status").textContent = { done: "完了しました", failed: "うまくいきませんでした", cancelled: "中止しました" }[r.status];
      $("#task-cancel").classList.add("hidden");
      if (r.why) {              // 何が起きて、何をすればよいか。くわしいことはログに
        $("#task-why").innerHTML = `<b>${esc(r.why.message)}</b>${(r.why.hints || []).map((x) => `<div>→ ${esc(x)}</div>`).join("")}`;
        $("#task-why").classList.remove("hidden");
      }
      const cb = this.onDone; this.onDone = null;
      this.stopping = r.status === "cancelled";
      if (cb) cb(r.status === "done", this.id, r.status);
      this.stopping = false;
    }
  },
};

$("#task-cancel").onclick = async () => {
  if (!Task.id) return;
  $("#task-cancel").disabled = true;
  $("#task-status").textContent = "止めています…";
  await api.post(`/api/task/${Task.id}/cancel`);
};
$("#task-close").onclick = () => { $("#taskbar").classList.add("hidden"); if (!Task.running) Task.pageTitle(""); };
$("#task-log-toggle").onclick = () => {
  const pre = $("#task-log");
  pre.classList.toggle("hidden");
  $("#task-log-toggle").textContent = pre.classList.contains("hidden") ? "ログを表示" : "ログを隠す";
};
$("#btn-quit").onclick = async () => {
  if (!confirm("アプリを終了しますか？（実行中の処理も止まります）")) return;
  await api.post("/api/shutdown");
  document.body.innerHTML = '<div style="padding:40px;font-family:sans-serif">終了しました。このタブは閉じて構いません。</div>';
};

// ファイル選択（この PC のダイアログを開く。離れた端末からは、ブラウザの中にデスクトップのフォルダを出す）
async function pickPath(kind, opts = {}) {
  if (App.remote) return remotePick(kind, opts);
  const r = await api.post("/api/pick", { kind, ...opts });
  return r.ok ? r.path : "";
}

/** 離れた端末用のファイル選択：デスクトップのフォルダをたどって選ぶ。 */
function remotePick(kind, opts = {}) {
  const exts = kind === "video" ? ".mp4,.mov,.m4v,.avi" : (opts.pattern || "").replace(/\*/g, "").replace(/\s+/g, ",");
  const title = { video: "動画を選ぶ", dir: "フォルダを選ぶ", save: "保存先を選ぶ" }[kind] || opts.title || "ファイルを選ぶ";
  return new Promise((resolve) => {
    const ov = h(`<div class="modal-back"><div class="modal card"><div class="row" style="justify-content:space-between"><b>${esc(title)}</b>
      <button class="btn sm ghost" id="x">閉じる</button></div>
      <div class="muted small" id="cur" style="word-break:break-all;margin:6px 0"></div>
      <div class="pointlist" id="list" style="max-height:55vh;overflow:auto"></div>
      <div class="row" id="foot" style="margin-top:10px"></div></div></div>`);
    document.body.appendChild(ov);
    const done = (v) => { ov.remove(); resolve(v || ""); };
    $("#x", ov).onclick = () => done("");
    const show = async (dir) => {
      const r = await api.get(`/api/browse?dir=${encodeURIComponent(dir)}&ext=${encodeURIComponent(kind === "dir" ? "" : exts)}`);
      if (!r.ok) return toast(r.error, "bad");
      $("#cur", ov).textContent = r.dir || "よく使う場所";
      const list = $("#list", ov);
      list.innerHTML = "";
      if (r.dir) {
        const up = h(`<div class="p"><span>📁</span><span style="flex:1">..（ひとつ上へ）</span></div>`);
        up.onclick = () => show(r.parent || "");
        list.appendChild(up);
      }
      for (const e of r.entries) {
        if (!e.dir && kind === "dir") continue;
        const size = e.size != null ? `<span class="muted small">${(e.size / 1024 / 1024).toFixed(1)} MB</span>` : "";
        const row = h(`<div class="p"><span>${e.dir ? "📁" : "🎬"}</span><span style="flex:1;word-break:break-all">${esc(e.name)}</span>${size}</div>`);
        row.onclick = () => (e.dir ? show(e.path) : done(e.path));
        list.appendChild(row);
      }
      const foot = $("#foot", ov);
      foot.innerHTML = "";
      if (r.dir && kind === "dir") {
        const b = h(`<button class="btn primary block">このフォルダにする</button>`);
        b.onclick = () => done(r.dir);
        foot.appendChild(b);
      }
      if (r.dir && kind === "save") {
        const f = h(`<div class="row" style="width:100%"><input class="input" style="flex:1" value="${esc(opts.name || "")}"><button class="btn primary">ここに保存</button></div>`);
        $("button", f).onclick = () => { const n = $("input", f).value.trim(); if (n) done(r.dir.replace(/[\\/]$/, "") + "\\" + n); };
        foot.appendChild(f);
      }
    };
    const start = opts.initial || (kind === "save" && App.state.out_root) || "";
    show(start);
  });
}

/** 離れた端末（スマホなど）から動画をデスクトップへ送る。送り終えたら保存先のパスを返す。 */
function uploadVideo() {
  return new Promise((resolve) => {
    const inp = h(`<input type="file" accept="video/*,.mov,.mp4" style="display:none">`);
    document.body.appendChild(inp);
    inp.onchange = async () => {
      const f = inp.files[0];
      inp.remove();
      if (!f) return resolve("");
      const N = 256 * 1024, q = new FormData();
      q.append("size", f.size);
      q.append("head", f.slice(0, N), "head");
      q.append("tail", f.slice(Math.max(0, f.size - N)), "tail");
      let c = {};
      try { c = await (await fetch("/api/upload/check", { method: "POST", body: q })).json(); } catch (e) { /* 送るときに分かる */ }
      if (c.ok === false) { toast(c.error, "bad"); return resolve(""); }
      if (c.path) { toast("前に送った同じ動画があるので、それを開きます"); return resolve(c.path); }
      const fd = new FormData();
      fd.append("file", f, f.name);
      const xhr = new XMLHttpRequest();
      const bar = h(`<div class="toast">動画を送っています… <b id="pct">0</b>%</div>`);
      document.body.appendChild(bar);
      xhr.upload.onprogress = (e) => { if (e.lengthComputable) $("#pct", bar).textContent = Math.round(100 * e.loaded / e.total); };
      xhr.onload = () => {
        bar.remove();
        let r = {};
        try { r = JSON.parse(xhr.responseText); } catch (e) { r = { ok: false, error: "送れませんでした" }; }
        if (!r.ok) { toast(r.error || "送れませんでした", "bad"); return resolve(""); }
        resolve(r.path);
      };
      xhr.onerror = () => { bar.remove(); toast("送れませんでした（通信が切れました）", "bad"); resolve(""); };
      xhr.open("POST", "/api/upload");
      xhr.send(fd);
    };
    inp.click();
  });
}

/** 開いている動画のコマの画像の番地（動画の印を付ける。付けないと、前に開いた動画のコマをブラウザが使い回す）。 */
const frameUrl = (i, w) => `/api/frame?i=${i}&w=${w}&v=${App.meta ? App.meta.tag : ""}`;

const MAX_KMH = 450;  // これより速い結果はありえないとみなす（batch.MAX_PLAUSIBLE_KMH と同じ）

/** 初速をそのまま信じてよいか。"odd"（ありえない速さ）・"wide"（95% の範囲が初速の 4 割より広いか、出せない）・""（よい）。 */
function speedDoubt(kmh, low, high) {
  if (kmh == null) return "";
  if (kmh > MAX_KMH) return "odd";
  return low == null || high == null || !Number.isFinite(low) || high - low > 0.4 * kmh ? "wide" : "";
}

/**
 * 解析の結果 1 つ（result.csv の行か、候補の結果）を speedDoubt で見る。
 * 「4 割」は、当てはめのばらつきだけの範囲で決めた境目。音のずれなども足して広げた範囲（ci_*）しか見ないと、よい結果にも印が付く。
 * そこで、足す前の範囲（同じ動画の中で比べるときの範囲）が結果に入っていれば、そちらで決める。画面に出す範囲は ci_* のまま。
 */
function resultDoubt(R) {
  return "speed_initial_kmh" in R
    ? speedDoubt(R.speed_initial_kmh, R.same_video_ci_low_kmh ?? R.speed_initial_ci_low_kmh, R.same_video_ci_high_kmh ?? R.speed_initial_ci_high_kmh)
    : speedDoubt(R.kmh, R.same_low_kmh ?? R.ci_low_kmh, R.same_high_kmh ?? R.ci_high_kmh);
}

/** 入れた数を読む（全角・「12.3 秒」も）。空なら null、読めなければ NaN。 */
function typedNumber(s) {
  const t = String(s).normalize("NFKC").trim().replace(/\s*(秒|s|fps)$/i, "");
  return t === "" ? null : Number(t);
}

function pathField(label, key, kind = "file", opts = {}) {
  const el = h(`<div class="field"><label>${label}</label><div class="pathbox">
    <input class="input" value="${esc(App.state[key] || "")}" placeholder="${esc(opts.placeholder || "")}"><button class="btn sm">選ぶ…</button></div></div>`);
  const input = $("input", el);
  input.onchange = () => App.save({ [key]: input.value.trim() });
  $("button", el).onclick = async () => {
    const p = await pickPath(kind, opts);
    if (p) { input.value = p; await App.save({ [key]: p }); if (opts.onPick) opts.onPick(p); }
  };
  return el;
}

// 生存確認（ブラウザを閉じるとサーバーが自動で止まる）
addEventListener("pagehide", () => navigator.sendBeacon("/api/bye"));     // 閉じたらアプリも終わる（開き直せば取り消し）
setInterval(() => { const seen = App.meta; api.get("/api/ping").then((r) => { reopened(r.run); if (seen === App.meta) videoChanged(r.video); if (r.task && !Task.running) return Task.resume(); }, () => {}); }, 10000);
