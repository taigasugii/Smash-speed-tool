// 各画面（キャリブレーションとアノテーション以外）
"use strict";

/** 動画を開く。captureFps を渡さなければ、その動画で前に入れた「実際の撮影 fps」を使う。 */
async function openVideo(path, captureFps) {
  const r = await api.post("/api/video", { path, capture_fps: captureFps });
  if (!r.ok) { toast(r.error, "bad"); return false; }
  App.meta = r.meta; App.calib = r.calib; App.state = r.state;
  videoChanged(r.meta.path);
  refreshNav();
  return true;
}

// =====================================================================
// ホーム
// =====================================================================
// 打った瞬間の求め方（result.csv の impact_method）の名前
const IMPACT_NAMES = { audio: "打球音", crossing: "軌道の交点", hitter_position: "打つ人の位置", first_frame: "最初に写ったコマ", manual: "手動" };

/** 最初の画面に出す「調べること」。id は、動画を開いた後に出す画面。 */
const AIMS = [
  { id: "drill", title: "基礎打ちの練習", what: "打った数・テンポ・何本続いたか", need: "コート合わせはいりません" },
  { id: "fastest", title: "スマッシュの速さ", what: "動画の中のスマッシュを速い順に並べる", need: "コート合わせが 1 回いります" },
  { id: "shots", title: "試合・ゲーム練習", what: "すべての球の種類と速さ、ラリー、選手の動き", need: "コート合わせが 1 回いります" },
];

App.views.home = {
  title: "ホーム",

  // ---- 開いている動画の状態と、次にすること（ROADMAP v2 の L2）
  // 順番は「動画を選ぶ → コートを合わせる（基礎打ちの解析は合わせなしで先にできる）→ 解析する → 見る」
  async renderStatus(el) {
    const r = await api.get("/api/home");
    if (r.out_problem) el.appendChild(h(`<div class="callout bad" style="margin-bottom:16px"><b>${esc(r.out_problem)}</b>
      <p style="margin:6px 0 8px">つながるまで、前に解析した動画も「まだ」に見えます（結果は消えていません）。</p><button class="btn sm" onclick="go('settings')">設定を開く</button></div>`));
    if (!r.ok || !r.video) return;
    const D = r.drill || {}, S = r.shots || {}, F = r.fastest || {};
    // 幅の広い速さは、1 本ずつの画面では「はっきりしない」と出る。ここだけ最高として見せない
    const sure = (F.runs || []).filter((R) => !resultDoubt(R)).map((R) => +R.kmh);
    const fastDesc = F.done ? `最高 <b>${fmt(sure.length ? Math.max(...sure) : F.best_kmh, 0)} km/h</b>${sure.length ? "" : "（はっきりしない値です）"}（詳しく解析した ${F.n_done} 本のうち）。${F.n_rest ? `まだ解析していないスマッシュらしい候補が ${F.n_rest} 個あります。` : ""}`
      : F.n_candidates ? `候補を ${F.n_candidates} 個見つけてあります。詳しく解析すると、速い順に並びます。`
        : r.calibrated ? "スマッシュだけを探して、速い順に並べます。" : "コートを合わせると探せます。";
    const next = r.next;
    const row = (key, done, title, desc, btn) => `<div class="hs-row ${done ? "done" : ""} ${next === key ? "next" : ""}" data-k="${key}">
        <span class="hs-mark">${done ? "✓" : next === key ? "→" : "・"}</span>
        <div class="hs-body"><b>${title}</b><div class="muted small">${desc}</div></div>${btn}</div>`;
    const prov = !r.calibrated && r.provisional;   // モデルが作った「仮の合わせ」があり、確かめるだけでよい
    const nextText = { calib: prov ? "次にすること：コートの仮の合わせを確かめる" : "次にすること：コートを合わせる", shots: "次にすること：ショットの一覧を作る",
      view: "次にすること：結果を見る", drill_done: "✓ 基礎打ちの解析は済みました" }[next] || "";
    const drillDesc = D.done
      ? `打った数 <b>${D.n_hits ?? "—"} 本</b>（1 分あたり ${fmt(D.hits_per_min, 1)} 本）。テンポや続いた本数は「結果を見る」で。`
      : "打った数と時刻を数えます。コート合わせがなくてもできます（練習の動画はここから）。";
    const shotsDesc = S.done
      ? `ショット <b>${S.n_shots ?? "—"} 本</b>（ラリー ${S.n_rallies ?? "—"}）を、種類と初速つきで並べました。`
      : r.calibrated ? "すべての球を、種類と初速つきで並べます。" : "コートを合わせると作れます。";
    const card = h(`<div class="card home-status"><div class="row" style="margin-bottom:6px">
        <h2 style="margin:0;flex:1">この動画の進み具合</h2><span class="badge info">${esc(nextText)}</span></div>
      ${row("video", true, "動画を開く", esc(r.video) + (r.other_name
        ? `<br>同じ名前の別の動画を前に解析しているので、この動画の結果とコート合わせは「${esc(r.other_name)}」という名前で分けて保存します。` : ""), "")}
      ${row("drill", D.done, "基礎打ちの解析", drillDesc,
        `${D.done ? `<button class="btn sm primary" id="hs-dview">結果を見る</button>` : ""}
         ${D.done ? `<button class="btn sm" id="hs-hl">見どころの動画を作る</button>` : ""}
         ${D.highlights ? `<button class="btn sm" id="hs-hlopen">見どころを開く</button>` : ""}
         <button class="btn sm ${!D.done && next === "calib" ? "" : "ghost"}" id="hs-drill">${D.done ? "解析し直す" : "基礎打ちを解析する"}</button>`)}
      ${row("calib", r.calibrated, "コートを合わせる", r.calibrated ? "このカメラ位置のコート合わせは済んでいます。" :
        prov ? "プログラムが作った「仮の合わせ」があります。線がラインに重なっているか見て、よければボタン 1 つで済みます。" :
        `${next === "drill_done" ? "シャトルの速さや球の種類も調べたいときだけ行います。" : ""}画面の位置を実際の距離にするために、コートのラインに合わせます（カメラを動かさなければ 1 回だけ）。`,
        `<button class="btn sm ${next === "calib" ? "primary" : "ghost"}" id="hs-calib">${r.calibrated ? "確かめる" : prov ? "仮の合わせを確かめる →" : "コートを合わせる →"}</button>`)}
      ${row("fastest", F.done, "いちばん速いスマッシュ", fastDesc,
        `<button class="btn sm ghost" id="hs-fast" ${r.calibrated ? "" : "disabled"}>${F.done ? "結果を見る" : F.n_candidates ? "続ける" : "スマッシュを探す"}</button>`)}
      ${row("shots", S.done, "ショットの一覧を作る", shotsDesc,
        `<button class="btn sm ${next === "shots" ? "primary" : "ghost"}" id="hs-shots" ${r.calibrated ? "" : "disabled"}>${S.done ? "一覧を見る" : "ショットの一覧へ →"}</button>`)}
      ${row("view", next === "view", "結果を見る", S.done ? "1 枚のレポート（印刷して PDF にもできます）と、日ごとの記録。" : "ショットの一覧ができると見られます。",
        `<button class="btn sm ${next === "view" ? "primary" : "ghost"}" id="hs-report" ${S.done ? "" : "disabled"}>レポートを開く</button>`)}
      </div>`);
    el.appendChild(card);
    // 練習の種類を選んでから解析する（基礎打ちの解析の画面。ROADMAP v2 の G6）
    $("#hs-drill", card).onclick = () => go("drill");
    if ($("#hs-dview", card)) $("#hs-dview", card).onclick = () => go("drill");
    // 基礎打ちの見どころ：長く続いた打ち合いの上位 3 本（シャトルの通り道・打球の印・続いた本数を重ねる）
    if ($("#hs-hl", card)) $("#hs-hl", card).onclick = () => Task.start("drill_highlights", { n: 3 }, (okk) => {
      toast(okk ? "見どころを書き出しました" : "書き出せませんでした（理由は画面の下に出ています）", okk ? "ok" : "bad");
      Task.finished(okk, "home", "home", "#hs-hlopen");
    }, "基礎打ちの見どころを書き出しています");
    if ($("#hs-hlopen", card)) $("#hs-hlopen", card).onclick = () =>
      openPath(D.highlights);
    $("#hs-calib", card).onclick = () => calibFor("home");
    $("#hs-fast", card).onclick = () => go("fastest");
    $("#hs-shots", card).onclick = () => go("shots");
    $("#hs-report", card).onclick = () => window.open("/report/shots", "_blank");
  },

  async render(el) {
    const m = App.meta;
    if (m) await this.renderStatus(el);
    el.appendChild(h(`<div class="hero">${m ? `
      <div class="card">
        <h2>スマッシュ 1 本を詳しく測るとき</h2>
        <p class="desc">左のメニューの 1〜5 を順に進めるだけです。各画面に、何をすればよいかを書いてあります。</p>
        <div class="steps-intro">
          <div class="s"><span class="n">手順 1</span><b>スマッシュを選ぶ</b><span class="muted small">動画の中の 1 本を、時間の範囲で選びます</span></div>
          <div class="s"><span class="n">手順 2</span><b>コートを合わせる</b><span class="muted small">コートの角などをクリックして、画面と実際の距離を対応させます（カメラを動かさなければ 1 回だけ）</span></div>
          <div class="s"><span class="n">手順 3</span><b>打つ人と着地点</b><span class="muted small">床の上を 2 回クリックします</span></div>
          <div class="s"><span class="n">手順 4・5</span><b>解析して結果を見る</b><span class="muted small">ボタンを押すと初速・平均速度が出ます</span></div>
        </div>
      </div>` : `
      <div class="card">
        <h2>動画から、何を調べますか？</h2>
        <p class="desc">調べたいことを押して動画を選ぶと、その画面が開きます。あとから別のことも調べられます。</p>
        <div class="aims">${AIMS.map((a) => `<button data-v="${a.id}"><b>${a.title}</b><span class="small">${a.what}</span><span class="muted small">${a.need}</span></button>`).join("")}</div>
      </div>`}
      <div class="card" id="home-open"></div></div>`));
    const box = $("#home-open", el);
    if (m) {
      box.appendChild(h(`<div><h2>開いている動画</h2>
        <p style="margin:6px 0 2px;font-weight:700;word-break:break-all">${esc(m.name)}</p>
        <div class="row small muted" style="margin-bottom:12px">
          <span class="badge">${m.width}×${m.height}</span><span class="badge">${fmt(m.fps, 2)} fps${m.vfr ? "（可変）" : ""}</span>
          <span class="badge">${fmt(m.duration, 1)} 秒</span><span class="badge ${m.has_audio ? "ok" : "warn"}">音声${m.has_audio ? "あり" : "なし"}</span>
          ${m.slow ? `<span class="badge info">撮影 ${m.capture_fps} fps として換算</span>` : ""}</div>
        <div class="row"><button class="btn" id="go1">手順 1 へ進む →</button><button class="btn" id="other">別の動画を開く</button></div></div>`));
      $("#go1", box).onclick = () => go("clip");
      $("#other", box).onclick = () => chooseVideo();
    } else {
      box.appendChild(h(`<div class="dropzone"><div class="icon">🎬</div>
        <p style="font-weight:700;margin:6px 0">解析する動画を選んでください</p>
        <p class="muted small" style="margin:0 0 14px">${App.remote
          ? "デスクトップにある動画を選ぶか、この端末（スマホなど）の動画をデスクトップへ送ってください。動画は自分の端末の間だけで送られます。"
          : "スマホ・カメラで撮った mp4 / mov。動画はこの PC から外には送られません。"}</p>
        <div class="row" style="justify-content:center"><button class="btn primary big" id="pick">${App.remote ? "デスクトップの動画を選ぶ…" : "動画を選ぶ…"}</button>
        ${App.remote ? '<button class="btn big" id="up">この端末の動画を送る…</button>' : ""}</div></div>`));
      $("#pick", box).onclick = () => chooseVideo();
      $$(".aims button", el).forEach((b) => { b.onclick = () => chooseVideo(b.dataset.v); });
      if (App.remote) $("#up", box).onclick = () => sendVideo();
    }
    const slow = h(`<div class="card"><h2>スロー動画の場合</h2>
      <p class="desc">240fps などで撮ったスロー動画は、書き出すと 30fps として記録されることがあります。その場合は実際の撮影 fps を入れてください（普通の動画は空欄のまま）。</p>
      <div class="row"><div class="field"><label>実際の撮影 fps</label><input class="input num" id="cfps" placeholder="例 240" value="${esc(App.state.capture_fps || "")}"></div>
      <button class="btn" id="apply" style="margin-top:20px">反映する</button></div></div>`);
    el.appendChild(slow);
    $("#apply", slow).onclick = async () => {
      const v = $("#cfps", slow).value.trim();
      if (!App.state.video) return toast("先に動画を選んでください", "bad");
      if (await openVideo(App.state.video, v || null)) { toast("反映しました", "ok"); go("home"); }
    };
    const demo = h(`<div class="card"><h2>はじめての方へ：お試し用の動画で一通り試す</h2>
      <p class="desc">正解（初速 288 km/h）がわかっている合成動画を作り、コート合わせ・打つ人と着地点・区間を自動で設定します。あとは手順 4 の「解析する」を押すだけです。</p>
      <button class="btn" id="demo">お試し用の動画を作って開く</button></div>`);
    el.appendChild(demo);
    $("#demo", demo).onclick = () => makeDemo();
  },
};

async function sendVideo() {
  const p = await uploadVideo();
  if (!p) return;
  videoOpened(await openVideo(p), "home");
}

/** 動画を開いた後の画面へ。コート合わせの要る画面は、合わせていなければ先にコート合わせへ。 */
function videoOpened(okk, view) {
  if (!okk) return;
  toast(App.meta.slow ? `動画を開きました（前に入れた撮影 ${App.meta.capture_fps} fps で計算します）` : "動画を開きました");
  const needsCourt = view === "fastest" || view === "shots";
  if (needsCourt && !stepDone("calib")) { toast("先にコートを合わせます（1 回だけ）。「次へ」を押すと、選んだ画面が開きます", "ok"); calibFor(view); } else go(view);
}

async function chooseVideo(view = "home") {
  const p = await pickPath("video", { initial: App.state.video ? App.state.video.replace(/[\\/][^\\/]*$/, "") : "" });
  if (!p) return;
  videoOpened(await openVideo(p), view);
}

async function makeDemo(speed = 80, fps = 240, exposure = 0) {
  await Task.start("synth", { speed, fps, exposure }, async (okk) => {
    if (!okk) return;
    const r = await api.get("/api/synth_info");
    if (!r.ok) return toast(r.error, "bad");
    App.state = (await api.get("/api/state")).state;
    await openVideo(App.state.video, null);
    App.state = (await api.get("/api/state")).state;
    refreshNav();
    toast(`お試し用の動画を開きました（正解の初速 ${r.info.speed0_kmh.toFixed(0)} km/h）`, "ok");
    go("analyze");
  }, "お試し用の動画を作成中");
}

// =====================================================================
// 手順 1：スマッシュを選ぶ
// =====================================================================
App.views.clip = {
  title: "手順 1　スマッシュを選ぶ",
  crumb: () => App.meta ? App.meta.name : "",
  async render(el) {
    if (!requireVideo(el)) return;
    const st = App.state;
    const ws = h(`<div class="workspace"><div class="left"></div><div class="side stack"></div></div>`);
    el.appendChild(ws);
    const left = $(".left", ws), side = $(".side", ws);
    const onsetRows = () => (st.onsets && st.onsets.video === App.meta.path ? st.onsets.rows : []);
    let ons = null;  // 「打球音から探す」カード（下で作る）。時間軸の描画はこれより先に走る
    const minS = () => +((ons && $("#mins", ons)?.value) || 20);
    const fv = new FrameView(left, { width: 1280 });
    const tl = new Timeline(left, { onSeek: (t, i) => fv.show(i), marks: () => onsetRows().filter((r) => r[1] >= minS()), range: () => [st.start, st.end] });
    this.tl = tl;
    side.appendChild(h(`<div class="callout">解析したいスマッシュを <b>1 本</b> 選びます。<br>動画を動かして、<b>打つ少し前</b>を「開始」、<b>シャトルが床に落ちた少し後</b>を「終了」にしてください（1 秒前後）。</div>`));
    const range = h(`<div class="card"><h2>解析する区間</h2>
      <div class="rangebox" style="margin-top:8px">
        <div><div class="muted small">開始</div><div class="v" id="v0">—</div><button class="btn sm block" id="set0">今の位置を開始に</button></div>
        <div><div class="muted small">終了</div><div class="v" id="v1">—</div><button class="btn sm block" id="set1">今の位置を終了に</button></div>
      </div>
      <div class="row" style="margin-top:10px"><button class="btn sm" id="play">▶ この区間を再生</button><span class="muted small" id="len"></span></div>
      <div class="callout warn hidden" id="long" style="margin-top:10px"><span id="longmsg"></span> 動画の中のスマッシュを全部調べるなら、次の画面で一度にできます。
        <div class="row" style="margin-top:8px;flex-wrap:wrap"><button class="btn sm" onclick="go('fastest')">いちばん速いスマッシュ</button><button class="btn sm" onclick="go('shots')">ショットの一覧</button></div></div>
      <div class="field" style="margin-top:10px"><label>この解析の名前（結果のフォルダ名。空欄なら自動）</label><input class="input" id="shot" value="${esc(st.shot || "")}" placeholder="例 朝の練習_1"></div>
      <button class="btn primary block" id="next" style="margin-top:12px">次へ：コートを合わせる →</button></div>`);
    side.appendChild(range);
    const upd = () => {
      $("#v0", range).textContent = st.start != null ? `${(+st.start).toFixed(3)} s` : "—";
      $("#v1", range).textContent = st.end != null ? `${(+st.end).toFixed(3)} s` : "—";
      $("#len", range).textContent = st.start != null && st.end != null ? `長さ ${(st.end - st.start).toFixed(2)} 秒` : "";
      const sec = st.start != null && st.end != null ? st.end - st.start : 0;
      $("#long", range).classList.toggle("hidden", sec <= 5);
      $("#longmsg", range).innerHTML = sec > ONE_SMASH_MAX_S ? `<b>スマッシュ 1 本には長すぎます</b>（${ONE_SMASH_MAX_S} 秒まで）。`
        : "スマッシュ 1 本にしては長めです。ほかの球が入ると、うまく測れません。";
      tl.draw();
    };
    $("#set0", range).onclick = async () => { await App.save({ start: +tl.t.toFixed(4) }); upd(); };
    $("#set1", range).onclick = async () => { await App.save({ end: +tl.t.toFixed(4) }); upd(); };
    $("#play", range).onclick = () => (st.start != null && st.end != null) ? tl.playRange(+st.start, +st.end) : toast("開始と終了を決めてください");
    $("#shot", range).onchange = (e) => App.save({ shot: e.target.value.trim() });
    $("#next", range).onclick = () => {
      if (!(st.start != null && st.end != null && +st.end > +st.start)) return toast("開始と終了を決めてください", "bad");
      if (!stepDone("clip")) return toast(`スマッシュ 1 本には長すぎます（${ONE_SMASH_MAX_S} 秒まで）。打つ少し前から、落ちた少し後までにしてください`, "bad");
      calibFor(null);
    };
    upd();

    ons = h(`<div class="card"><h2>打球音から探す</h2>
      <p class="desc">ラケットで打った音の候補を探し、上の時間軸にオレンジの線で表示します。クリックするとその少し前へ移動します。
        「区間にする」を押すと、その音の少し前から 2 秒を区間にします。</p>
      <div class="row"><button class="btn" id="find">打球音を探す</button>
      <label class="small muted">強さ <input class="input num" id="mins" value="20" style="width:64px;height:30px"> 以上</label></div>
      <div class="seg" id="osort" style="margin-top:10px"><button data-v="strong">強い順</button><button data-v="time">時刻順</button></div>
      <div class="onsets" id="list" style="margin-top:10px"></div></div>`);
    side.appendChild(ons);
    const fill = () => {
      const list = $("#list", ons); list.innerHTML = "";
      const rows = onsetRows().filter((r) => r[1] >= minS());
      const sort = this.osort || (rows.length > 30 ? "strong" : "time");     // 多いときは、スマッシュらしい強い音から
      $$("#osort button", ons).forEach((b) => { b.classList.toggle("on", b.dataset.v === sort); b.onclick = () => { this.osort = b.dataset.v; fill(); }; });
      $("#osort", ons).classList.toggle("hidden", !rows.length);
      if (!rows.length) { list.innerHTML = `<div class="muted small" style="padding:10px">まだありません</div>`; return; }
      const mx = rows.reduce((x, r) => Math.max(x, r[1]), 1);
      if (sort === "strong") rows.sort((a, b) => b[1] - a[1]);
      const add = ([t, s]) => {
        const o = h(`<div class="o"><span>${t.toFixed(2)} s</span><span style="width:110px"><div class="bar" style="width:${(100 * s / mx).toFixed(0)}%"></div></span><button class="btn sm">区間にする</button></div>`);
        o.onclick = () => tl.seek(t - 0.3);
        $("button", o).onclick = async (e) => {
          e.stopPropagation();
          await App.save({ start: +Math.max(0, t - 0.3).toFixed(4), end: +Math.min(App.meta.duration, t + 1.7).toFixed(4) });
          upd();
          tl.seek(st.start);
        };
        list.appendChild(o);
      };
      const more = (n) => {
        rows.slice(n, n + 30).forEach(add);
        if (n + 30 >= rows.length) return;
        const b = h(`<button class="btn sm block ghost">続きを出す（残り ${rows.length - n - 30} 個）</button>`);
        b.onclick = () => { b.remove(); more(n + 30); };
        list.appendChild(b);
      };
      more(0);
      tl.draw();
    };
    $("#mins", ons).oninput = fill;
    $("#find", ons).onclick = () => {
      if (!App.meta.has_audio && !st.audio) return toast("この動画には音声がありません。動画を見て区間を決めてください。", "bad");
      const video = App.meta.path;
      Task.start("onsets", {}, async (okk, id) => {
        if (!okk) return;
        const r = await api.get(`/api/onsets?task=${id}`);
        if (App.meta.path !== video) return;     // 探している間に別の動画を開いた
        st.onsets = { video, rows: r.rows };
        fill();
        toast(`打球音の候補が ${r.rows.length} 個見つかりました`, "ok");
      }, "打球音を探しています");
    };
    fill();
    tl.seek(st.start != null ? +st.start : 0);
  },
};

// =====================================================================
// 手順 3：打つ人と着地点（＋検出範囲）
// =====================================================================
App.views.plane = {
  title: "手順 3　打つ人と着地点",
  crumb: () => App.meta ? App.meta.name : "",
  async render(el) {
    if (!requireVideo(el) || !requireCalib(el)) return;
    const st = App.state;
    if (!App.landmarks) App.landmarks = await api.get("/api/landmarks");
    const ov = (await api.get("/api/calib/overlay")).overlay;
    let tool = st.hitter ? (st.landing ? "none" : "landing") : "hitter";
    const ws = h(`<div class="workspace"><div class="left"></div><div class="side stack"></div></div>`);
    el.appendChild(ws);
    const left = $(".left", ws), side = $(".side", ws);
    const proj = {};
    const updateProj = async () => {
      const pts = [st.hitter, st.landing].map((p) => p ? [p.x, p.y, 0] : [0, 0, 0]);
      const r = await api.post("/api/project", { points: pts });
      proj.hitter = st.hitter ? r.points[0] : null; proj.landing = st.landing ? r.points[1] : null;
      fv.redraw();
    };
    const fv = new FrameView(left, {
      width: 1920, loupe: true,
      draw: (ctx, f) => {
        drawCourtOverlay(ctx, f, ov, 0.55);
        if (proj.hitter && proj.landing) drawPolyline(ctx, f, [proj.hitter, proj.landing], "#60a5fa", 3, [10, 6]);
        if (proj.hitter) drawMarker(ctx, f, ...proj.hitter, "#f97316", "打つ人の足元", "dot");
        if (proj.landing) drawMarker(ctx, f, ...proj.landing, "#ef4444", "着地点", "dot");
        if (st.roi) {
          const [a, b] = [f.toScreen(st.roi[0], st.roi[1]), f.toScreen(st.roi[2], st.roi[3])];
          ctx.strokeStyle = "#22d3ee"; ctx.lineWidth = 2; ctx.setLineDash([8, 5]); ctx.strokeRect(a[0], a[1], b[0] - a[0], b[1] - a[1]); ctx.setLineDash([]);
          ctx.fillStyle = "#22d3ee"; ctx.font = "bold 12px sans-serif"; ctx.fillText("検出する範囲", a[0] + 6, a[1] + 16);
        }
      },
      onClick: async (u, v) => {
        if (tool !== "hitter" && tool !== "landing") return;
        const r = await api.post("/api/floor", { u, v });
        if (!r.ok) return toast(r.error, "bad");
        const key = tool;
        await App.save({ [key]: { x: r.x, y: r.y } });
        tool = key === "hitter" && !st.landing ? "landing" : "none";
        await updateProj(); refresh();
      },
      onRect: async (rect) => { if (tool === "roi") { await App.save({ roi: rect.map((v) => Math.round(v)) }); tool = "none"; fv.mode = "click"; refresh(); fv.redraw(); } },
    });
    // 手順 1 で探した打球音のうち、区間の中のもの。いちばん強い音を、打った瞬間とみなしてそこから始める
    const hits = (st.onsets && st.onsets.video === App.meta.path ? st.onsets.rows : []).filter((r) => r[0] >= st.start && r[0] <= st.end);
    const hit = hits.reduce((x, r) => (!x || r[1] > x[1] ? r : x), null);
    const tl = new Timeline(left, { onSeek: (t, i) => fv.show(i), marks: () => hits, range: () => [st.start, st.end] });

    side.appendChild(h(`<div class="callout">シャトルは「打つ人の足元」と「着地点」を通る<b>縦の面</b>の中を飛ぶとして計算します。<br>動画を動かして、それぞれの位置を<b>床の上で</b>クリックしてください。
      <div class="small" style="margin-top:6px"><b>①はていねいに</b>（1 m ずれると、速さが 1 割近く変わることがあります）。②は<b>飛んだ向き</b>が合っていれば、落ちた所がだいたいでもかまいません。</div></div>`));
    const card = h(`<div class="card"><h2>位置を決める</h2>
      <div class="stack" style="margin-top:10px">
        <button class="btn block" data-t="hitter"></button>
        <button class="btn block" data-t="landing"></button>
      </div>
      <div class="row small" style="margin-top:8px;gap:8px;flex-wrap:wrap"><button class="btn sm" id="autohit">① を選手の立ち位置から入れる</button>
        <span class="muted">${hit ? "打った音の瞬間のコマを出しています。違っていれば、" : ""}打った瞬間のコマに動かしてから押します（数秒〜20 秒ほどかかります）</span></div>
      <div id="dia" style="margin-top:12px"></div>
      <details class="adv"><summary>数値で入力する（コート座標 m）</summary>
        <p class="muted small">原点はネット直下のコート中央、打つ人の側が x &lt; 0。</p>
        <div class="grid2">
          <div class="field"><label>打つ人 x, y</label><div class="row"><input class="input num" data-k="hitter.x"><input class="input num" data-k="hitter.y"></div></div>
          <div class="field"><label>着地点 x, y</label><div class="row"><input class="input num" data-k="landing.x"><input class="input num" data-k="landing.y"></div></div>
        </div></details>
      <button class="btn primary block" id="next" style="margin-top:14px">次へ：解析する →</button></div>`);
    side.appendChild(card);
    const roiCard = h(`<div class="card"><h2>検出する範囲（任意）</h2>
      <p class="desc">ふつうは不要です。①②を指定すると、打つ人から着地点までの空間に自動で絞り込み、打球音の時刻に打点から飛び出したシャトルを探します。それでも選手の動きなどと間違えるときだけ、シャトルが飛ぶ範囲を四角で囲みます。</p>
      <div class="row"><button class="btn" id="roi"></button><button class="btn ghost" id="roiclr">消す</button></div></div>`);
    side.appendChild(roiCard);

    const refresh = () => {
      const lab = { hitter: "① 打つ人の足元", landing: "② シャトルの着地点" };
      for (const b of $$("[data-t]", card)) {
        const k = b.dataset.t, p = st[k];
        b.className = "btn block" + (tool === k ? " primary" : "");
        b.innerHTML = `${lab[k]}　${p ? `<span class="badge ${tool === k ? "" : "ok"}">x ${fmt(p.x, 2)} / y ${fmt(p.y, 2)} m</span>` : '<span class="badge warn">未設定</span>'}`;
        b.onclick = () => { tool = k; fv.mode = "click"; refresh(); };
      }
      for (const inp of $$("[data-k]", card)) { const [k, c] = inp.dataset.k.split("."); inp.value = st[k] ? st[k][c] : ""; }
      fv.setTip(tool === "hitter" ? "打つ人の足元（床）をクリック" : tool === "landing" ? "シャトルが落ちた所（床）をクリック。画面の外なら数値で入力" : tool === "roi" ? "シャトルが飛ぶ範囲をドラッグで囲む" : "");
      $("#dia", card).innerHTML = Court.svg(App.landmarks, {
        theta: (App.calib && App.calib.view && App.calib.view.theta) || 0, camera: true,
        points: [st.hitter && { ...st.hitter, color: "#f97316", label: "打つ人" }, st.landing && { ...st.landing, color: "#ef4444", label: "着地" }].filter(Boolean),
        line: st.hitter && st.landing ? [[st.hitter.x, st.hitter.y], [st.landing.x, st.landing.y]] : null,
      });
      $("#roi", roiCard).textContent = tool === "roi" ? "動画の上をドラッグしてください" : st.roi ? "範囲を描き直す" : "範囲を囲む";
      $("#roi", roiCard).className = "btn" + (tool === "roi" ? " primary" : "");
    };
    for (const inp of $$("[data-k]", card)) inp.onchange = async () => {
      const [k, c] = inp.dataset.k.split(".");
      const cur = { ...(st[k] || { x: 0, y: 0 }) }; cur[c] = +inp.value;
      await App.save({ [k]: cur }); await updateProj(); refresh();
    };
    $("#autohit", card).onclick = async (e) => {
      const btn = e.target;
      btn.disabled = true; btn.textContent = "選手を探しています…";
      try {
        const r = await api.post("/api/hitter/auto", { t: tl.t });
        if (!r.ok) return toast(r.error, "bad");
        await App.save({ hitter: { x: r.x, y: r.y } });
        if (tool === "hitter") tool = st.landing ? "none" : "landing";
        toast(`打つ人の足元を入れました（x ${fmt(r.x, 2)} / y ${fmt(r.y, 2)} m${r.airborne ? "。跳んでいたので、跳ぶ前後の床の位置です" : ""}）`, "ok");
        await updateProj(); refresh();
      } finally { btn.disabled = false; btn.textContent = "① を選手の立ち位置から入れる"; }
    };
    $("#roi", roiCard).onclick = () => { tool = "roi"; fv.mode = "rect"; refresh(); };
    $("#roiclr", roiCard).onclick = async () => { await App.save({ roi: null }); refresh(); fv.redraw(); };
    $("#next", card).onclick = () => (st.hitter && st.landing) ? go("analyze") : toast("2 か所とも決めてください", "bad");
    refresh(); await updateProj();
    tl.seek(hit ? hit[0] : st.start != null ? +st.start : 0);
  },
};

// =====================================================================
// 手順 4：解析する
// =====================================================================
const IMPACT = [["auto", "自動（おすすめ）", "打球音 → 打点前の軌道との交点 → 打つ人の位置、の順に使えるものを使います"],
  ["audio", "打球音", "動画の音声から打った瞬間を探します"], ["crossing", "軌道の交点", "飛んできたシャトルと打ち返したシャトルの軌道が交わる時刻"],
  ["hitter_position", "打つ人の位置", "当てはめた軌道が打つ人の位置を通る時刻"], ["first_frame", "最初に写ったコマ", "低 fps では誤差が大きくなります"],
  ["manual", "手動で指定", "下に時刻を入れます"]];

App.views.analyze = {
  title: "手順 4　解析する",
  crumb: () => App.meta ? App.meta.name : "",
  async render(el) {
    if (!requireVideo(el)) return;
    const st = App.state;
    const items = [
      ["clip", "解析する区間", st.start != null && st.end != null ? `${(+st.start).toFixed(2)} 〜 ${(+st.end).toFixed(2)} s（${(st.end - st.start).toFixed(2)} 秒）` : "まだ決めていません"],
      ["calib", "コートの合わせ込み", App.calib && !App.calib.error ? `ずれ ${fmt(App.calib.rmse_px, 1)} px・${App.calib.n_points} 点${App.calib.rmse_px > 20 || App.calib.n_points < 6 ? "（大きすぎます）" : ""}` : "まだです"],
      ["plane", "打つ人と着地点", st.hitter && st.landing ? `打つ人 (${fmt(st.hitter.x, 2)}, ${fmt(st.hitter.y, 2)}) → 着地 (${fmt(st.landing.x, 2)}, ${fmt(st.landing.y, 2)}) m` : "まだ決めていません（空のままでも自動で推定しますが、精度は下がります）"],
    ];
    const g = h(`<div class="grid2"><div class="card"><h2>準備の確認</h2><div class="checklist"></div></div>
      <div class="card"><h2>設定</h2>
        <div class="field"><label>打った瞬間（打点時刻）の求め方</label><select class="input" id="imp">${IMPACT.map(([v, l]) => `<option value="${v}">${l}</option>`).join("")}</select>
        <span class="muted small" id="impd"></span></div>
        <div class="field hidden" id="manual" style="margin-top:8px"><label>打点時刻 [s]</label><input class="input num" id="impt" value="${esc(st.impact_time ?? "")}"></div>
        <details class="adv"><summary>詳細設定</summary>
          <div class="stack" style="margin-top:10px">
            <div class="field"><label>シャトルの見つけ方</label><div class="seg" id="det"><button data-v="baseline">ふつう（背景との差）</button><button data-v="labels">手でつけた位置</button><button data-v="tracknet">TrackNetV3（要準備）</button></div>
              <span class="muted small">「手でつけた位置」は、研究ツールの「正解ラベルを付ける」で保存した位置を使います（打った瞬間の印があれば、その後のコマを使います）。</span></div>
            <div class="field"><label>信頼区間（誤差の幅）の計算</label><div class="seg" id="ci"><button data-v="jacobian">速い</button><button data-v="bootstrap">丁寧（遅い）</button><button data-v="none">出さない</button></div></div>
            <label class="row small"><input type="checkbox" id="ovl"> 結果を描き込んだ動画も作る</label>
            <div id="audio"></div>
          </div></details>
      </div></div>`);
    el.appendChild(g);
    const cl = $(".checklist", g);
    const calibBad = App.calib && !App.calib.error && (App.calib.rmse_px > 20 || App.calib.n_points < 6);
    for (const [id, name, val] of items) {
      const okk = stepDone(id) && !(id === "calib" && calibBad);
      const row = h(`<div class="ci"><span class="ic ${okk ? "ok" : "ng"}">${okk ? "✓" : "!"}</span><span class="t"><b>${name}</b><span class="muted small">${esc(val)}</span></span><button class="btn sm ghost">${okk ? "変更" : "設定する"}</button></div>`);
      $("button", row).onclick = () => go(id);
      cl.appendChild(row);
    }
    const sel = $("#imp", g); sel.value = st.impact_method || "auto";
    const showImp = () => { $("#impd", g).textContent = IMPACT.find((x) => x[0] === sel.value)[2]; $("#manual", g).classList.toggle("hidden", sel.value !== "manual"); };
    sel.onchange = () => { App.save({ impact_method: sel.value }); showImp(); }; showImp();
    $("#impt", g).onchange = (e) => {
      const v = typedNumber(e.target.value);
      if (Number.isNaN(v)) { e.target.value = App.state.impact_time ?? ""; return toast("打点時刻は、秒の数で入れてください（例 12.34）", "bad"); }
      e.target.value = v ?? "";
      App.save({ impact_time: v });
    };
    const seg = (id, key, def) => { const s = $(id, g); const set = (v) => { $$("button", s).forEach((b) => b.classList.toggle("on", b.dataset.v === v)); }; set(st[key] || def); $$("button", s).forEach((b) => b.onclick = () => { App.save({ [key]: b.dataset.v }); set(b.dataset.v); }); };
    seg("#det", "detector", "baseline"); seg("#ci", "ci", "jacobian");
    const ovl = $("#ovl", g); ovl.checked = st.overlay !== false; ovl.onchange = () => App.save({ overlay: ovl.checked });
    $("#audio", g).appendChild(pathField("別の音声ファイル（任意・WAV）", "audio", "file", { label: "WAV", pattern: "*.wav" }));

    const ready = stepDone("clip") && stepDone("calib") && !calibBad;
    const runCard = h(`<div class="card" style="margin-top:16px;text-align:center">
      ${calibBad ? `<div class="callout bad" style="text-align:left;margin-bottom:12px"><b>コートの合わせ込みのずれが ${fmt(App.calib.rmse_px, 0)} px（${App.calib.n_points} 点）と大きいため、解析できません。</b>
        このまま計算すると速度が大きく狂います。手順 2 で、ずれの大きい点を直してください（目安：5 px 以下、6 点以上）。
        <div style="margin-top:8px"><button class="btn sm" onclick="go('calib')">手順 2 へ</button></div></div>` : ""}
      <button class="btn primary big" id="run" ${ready ? "" : "disabled"} style="min-width:280px">▶ 解析する</button>
      <p class="muted small" style="margin:8px 0 0">${ready ? "4K の動画では 1〜3 分ほどかかります。進み具合は画面の下に出ます。" : "区間とコートの合わせ込みが済むと押せます。"}</p></div>`);
    el.appendChild(runCard);
    const errBox = h(`<div></div>`);
    el.appendChild(errBox);
    $("#run", runCard).onclick = () => { errBox.innerHTML = ""; const video = App.meta.path; Task.start("analyze", {}, async (okk, id, status) => {
      if (App.meta.path !== video) return Task.finished(okk, "result", "analyze");       // 解析の間に別の動画を開いた
      App.state = (await api.get("/api/state")).state;
      refreshNav();
      if (okk) { toast("解析が終わりました", "ok"); Task.finished(true, "result", "analyze"); return; }
      if (status === "cancelled") return;
      const why = (await api.get(`/api/task/${id}`)).why || {};
      const msg = why.message ? [why.message] : [], hints = why.hints || [];
      errBox.appendChild(h(`<div class="callout bad" style="margin-top:16px"><b>解析できませんでした。</b>
        ${msg.length ? `<p style="margin:6px 0">${esc(msg.join(" "))}</p>` : `<p style="margin:6px 0">画面の下の「ログを表示」で詳細を確認してください。</p>`}
        ${hints.length ? `<b>次のことを試してください</b><ol style="margin:6px 0 0;padding-left:20px">${hints.map((x) => `<li>${esc(x)}</li>`).join("")}</ol>` : ""}</div>`));
      errBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
      toast("解析できませんでした。理由を画面に表示しました。", "bad");
    }, "解析しています"); };
  },
};

// =====================================================================
// 手順 5：結果
// =====================================================================
App.views.result = {
  title: "手順 5　結果",
  crumb: () => "",
  async render(el, opts = {}) {
    const r = await api.get("/api/result" + (opts.dir ? `?dir=${encodeURIComponent(opts.dir)}` : ""));
    if (!r.ok) { el.appendChild(h(`<div class="card"><h2>まだ結果がありません</h2><p class="desc">手順 4 で解析すると、ここに表示されます。</p><button class="btn primary" onclick="go('analyze')">手順 4 へ</button></div>`)); return; }
    $("#page-crumb").textContent = r.row.shot;
    const R = r.row;
    const ciOk = R.speed_initial_ci_low_kmh != null;
    const quality = [];
    const doubt = resultDoubt(R);
    if (doubt === "odd") quality.push(["bad", `初速 ${fmt(R.speed_initial_kmh, 0)} km/h は<b>ありえない速さ</b>なので、使わないでください。シャトルではない物を追ったか、打つ人の足元・着地点がずれています。手順 3 を見直してから、もう一度解析してください`]);
    else if (doubt === "wide") quality.push(["warn", ciOk
      ? `初速が<b>はっきりしません</b>（95% の範囲が ${fmt(R.speed_initial_ci_low_kmh, 0)}〜${fmt(R.speed_initial_ci_high_kmh, 0)} km/h と広い）。打つ人の足元・着地点を直すと、狭くなることがあります`
      : "初速がどのくらい確かかを求められませんでした。目安として見てください"]);
    if (R.rms_px > 10) quality.push(["bad", "画面上のずれが大きい（" + fmt(R.rms_px, 1) + " px）。シャトルの検出かコートの合わせ込みを確認してください"]);
    else if (R.rms_px > 4) quality.push(["warn", "画面上のずれがやや大きい（" + fmt(R.rms_px, 1) + " px）"]);
    else quality.push(["ok", "画面上のずれは小さい（" + fmt(R.rms_px, 1) + " px）"]);
    if (R.n_frames_used < 6) quality.push(["bad", `使えたコマが ${R.n_frames_used} 個と少ない。手順 3 の「打つ人の足元」「着地点」を正確に指定し直すか、「検出する範囲」で打った後にシャトルが飛ぶ範囲を囲むと拾いやすくなります`]);
    else quality.push(["ok", `${R.n_frames_used} コマを使って計算`]);
    const impName = esc(IMPACT_NAMES[R.impact_method] || R.impact_method);
    quality.push([R.impact_method === "audio" || R.impact_method === "manual" ? "ok" : "warn", `打った瞬間は「${impName}」から推定（±${fmt(R.impact_sigma_s * 1000, 1)} ms）`]);

    el.appendChild(h(`<div class="kpis">
      <div class="kpi main"><div class="l">初速（打った直後の速さ）</div><div class="v">${fmt(R.speed_initial_kmh, 1)}<small>km/h</small></div>
        <div class="s">${fmt(R.speed_initial_mps, 1)} m/s　${ciOk ? `95% の範囲 ${fmt(R.speed_initial_ci_low_kmh, 0)}〜${fmt(R.speed_initial_ci_high_kmh, 0)} km/h` : "範囲は求められませんでした"}</div></div>
      <div class="kpi"><div class="l">平均速度（飛んだ道のり）</div><div class="v">${fmt(R.speed_mean_path_kmh, 1)}<small>km/h</small></div><div class="s">直線距離ベース ${fmt(R.speed_mean_straight_kmh, 1)} km/h</div></div>
      <div class="kpi"><div class="l">着地直前の速さ</div><div class="v">${fmt(R.speed_arrival_kmh, 1)}<small>km/h</small></div><div class="s">初速の ${fmt(R.deceleration_ratio * 100, 0)}%（減速率）</div></div>
      <div class="kpi"><div class="l">飛行時間・距離</div><div class="v">${fmt(R.flight_time_s, 3)}<small>秒</small></div><div class="s">${fmt(R.path_length_m, 2)} m を飛行</div></div></div>`));
    const q = h(`<div class="card" style="margin-top:16px"><h2>結果の信頼性</h2><div class="stack" style="margin-top:8px"></div>
      <p class="muted small" style="margin:10px 0 0">参考：単純に 2 コマの間の距離から計算すると ${fmt(R.naive_first_interval_kmh, 1)} km/h（低い fps ほど実際より小さく出ます）。</p></div>`);
    for (const [k, t] of quality) $(".stack", q).appendChild(h(`<div class="row"><span class="badge ${k}">${k === "ok" ? "✓ 良好" : k === "warn" ? "注意" : "要確認"}</span><span>${t}</span></div>`));
    if (r.log.length) q.appendChild(h(`<details class="adv"><summary>計算のくわしいメモ（${r.log.length} 件）</summary>
      <ul class="muted small" style="margin:6px 0 0;padding-left:20px">${r.log.map((l) => `<li>${esc(l)}</li>`).join("")}</ul></details>`));
    // 今の動画のいまの結果を見ているときだけ、次にすることを出す（「結果の一覧」で開いた古い結果では、今の手順 1・3 とは別のもの）
    if (App.meta && r.current) {
      const poor = quality.some(([k]) => k !== "ok");
      const next = h(`<div class="row" style="margin-top:12px"><button class="btn${poor ? " primary" : ""}" id="fix">打つ人と着地点を直す</button><button class="btn${poor ? "" : " primary"}" id="another">同じ動画の別のスマッシュを測る</button></div>`);
      $("#fix", next).onclick = () => go("plane");
      $("#another", next).onclick = () => go("clip");
      q.appendChild(next);
    }
    el.appendChild(q);
    const figs = [["image_fit", "画面上の当てはめ"], ["speed_time", "速さの変化"], ["trajectory", "飛んだ軌道（横・上から）"], ["overlay", "結果を描き込んだ動画"]].filter(([k]) => r.files[k]);
    const fc = h(`<div class="card" style="margin-top:16px"><div class="tabs"></div><div id="fig"></div>
      <div class="row" style="margin-top:10px"><button class="btn sm pc-only" id="folder">結果のフォルダを開く</button><button class="btn sm" id="csv">CSV を開く</button><span class="spacer" style="flex:1"></span><button class="btn sm" onclick="go('list')">ほかの結果を見る</button></div></div>`);
    el.appendChild(fc);
    const show = (k) => {
      $$(".tabs button", fc).forEach((b) => b.classList.toggle("on", b.dataset.k === k));
      $("#fig", fc).innerHTML = k === "overlay" ? `<video class="figure" src="${fileUrl(r.files[k])}" controls autoplay muted loop></video>` : `<img class="figure" src="${fileUrl(r.files[k])}">`;
    };
    for (const [k, l] of figs) { const b = h(`<button data-k="${k}">${l}</button>`); b.onclick = () => show(k); $(".tabs", fc).appendChild(b); }
    if (figs.length) show(figs[0][0]);
    $("#folder", fc).onclick = () => openPath(r.dir);
    $("#csv", fc).onclick = () => openPath(r.files.csv);
  },
};

// =====================================================================
// 結果の一覧
// =====================================================================
App.views.list = {
  title: "結果の一覧",
  // 動画 1 本ずつの解析（基礎打ち・ショットの一覧）
  async sessions(el) {
    const r = await api.get("/api/sessions");
    const rows = r.rows || [];
    const c = h(`<div class="card"><h2>動画ごとの解析（${rows.length} 件）</h2>
      <div style="overflow:auto"><table class="tbl stack-sm"><thead><tr><th>動画</th><th>解析</th><th>内容</th><th>解析した日時</th><th></th></tr></thead><tbody></tbody></table></div></div>`);
    el.appendChild(c);
    const tb = $("tbody", c);
    if (!rows.length) tb.appendChild(h(`<tr><td colspan="5" class="muted">まだありません。「基礎打ちの解析」か「ショットの一覧」で解析すると、ここに並びます</td></tr>`));
    for (const R of rows) {
      const what = R.kind === "drill"
        ? [R.label, R.n != null ? `${R.n} 本` : "", R.longest ? `最長 ${R.longest} 本続いた${R.rough ? "（目安）" : ""}` : ""]
        : [R.n != null ? `${R.n} 本` : "", R.n_rallies != null ? `ラリー ${R.n_rallies} 回` : "", R.fastest ? `スマッシュの最高 ${fmt(R.fastest, 0)} km/h` : ""];
      const tr = h(`<tr><td><b>${esc(R.name)}</b>${R.video_exists ? "" : `<div class="muted small">動画が元の場所にありません</div>`}</td>
        <td>${R.kind === "drill" ? "基礎打ち" : "ショットの一覧"}</td><td>${esc(what.filter(Boolean).join("・"))}</td>
        <td class="muted small">${new Date(R.mtime * 1000).toLocaleString("ja-JP")}</td>
        <td class="r" style="white-space:nowrap"><button class="btn sm" data-a="open" ${R.video_exists ? "" : "disabled"}>開く</button>
          <button class="btn sm ghost" data-a="rep" ${R.report ? "" : "disabled"}>レポート</button></td></tr>`);
      $("[data-a=open]", tr).onclick = async () => { if (await openVideo(R.video)) go(R.kind); };
      $("[data-a=rep]", tr).onclick = () => window.open(`/report/saved?dir=${encodeURIComponent(R.dir)}`, "_blank");
      tb.appendChild(tr);
    }
    foldRows($("table", c), this, "sessions");
  },
  async render(el) {
    await this.sessions(el);
    const r = await api.get("/api/results");
    const hidden = r.rows.filter((R) => R.hidden), showHidden = this.showHidden && hidden.length > 0;
    const list = showHidden ? hidden : r.rows.filter((R) => !R.hidden);
    const c = h(`<div class="card"><div class="row" style="margin-bottom:10px"><h2 style="margin:0;flex:1">スマッシュ 1 本ずつの解析（${showHidden ? "一覧から外したもの " : ""}${list.length} 件）</h2>
      <button class="btn sm" id="sum">集計表（CSV）を作る</button><button class="btn sm pc-only" id="open">出力フォルダを開く</button></div>
      <div class="seg" id="srt" style="margin-bottom:8px"><button data-v="new">新しい順</button><button data-v="speed" title="ありえない速さのものは最後に並べます">速い順</button></div>
      ${hidden.length ? `<button class="btn sm ghost" id="hid" style="margin-bottom:8px">${showHidden ? "一覧に戻る" : `一覧から外した ${hidden.length} 件を見る`}</button>` : ""}
      <div style="overflow:auto"><table class="tbl stack-sm"><thead><tr><th>名前</th><th class="r">初速 km/h</th><th class="r">95% の範囲</th><th class="r">平均 km/h</th><th class="r">fps</th><th>打点の求め方</th><th class="r">ずれ px</th><th>日時</th><th></th></tr></thead><tbody></tbody></table></div></div>`);
    el.appendChild(c);
    const tb = $("tbody", c);
    if (!list.length) tb.appendChild(h(`<tr><td colspan="9" class="muted">${hidden.length ? "すべて一覧から外してあります" : "まだありません"}</td></tr>`));
    if (hidden.length) $("#hid", c).onclick = () => { this.showHidden = !showHidden; go("list"); };
    const sort = this.sort || "new";
    $$("#srt button", c).forEach((b) => { b.classList.toggle("on", b.dataset.v === sort); b.onclick = () => { this.sort = b.dataset.v; go("list"); }; });
    const speed = (R) => R.speed_initial_kmh == null ? -2 : speedDoubt(R.speed_initial_kmh, 0, 0) === "odd" ? -1 : R.speed_initial_kmh;
    if (sort === "speed") list.sort((a, b) => speed(b) - speed(a));
    for (const R of list) {
      const ci = R.speed_initial_ci_low_kmh != null ? `${fmt(R.speed_initial_ci_low_kmh, 0)}–${fmt(R.speed_initial_ci_high_kmh, 0)}` : "—";
      const q = R.rms_px > 10 ? "bad" : R.rms_px > 4 ? "warn" : "ok";
      const doubt = { odd: ' <span class="badge bad">ありえない速さ</span>', wide: ` <span class="badge warn">${R.speed_initial_ci_low_kmh == null ? "確かさ不明" : "幅が広い"}</span>`, "": "" }[resultDoubt(R)];
      // まとめて解析したスマッシュは名前が「smash_01_2.1s」なので、どの動画のものか（入っているフォルダ）も出す
      const from = (/[\\/]([^\\/]+)_smashes[\\/]/.exec(R.dir || "") || [])[1];
      const tr = h(`<tr class="click"><td><b>${esc(R.shot)}</b>${from ? `<div class="muted small">${esc(from)}</div>` : ""}</td><td class="r" data-l="初速 km/h"><b>${fmt(R.speed_initial_kmh, 1)}</b></td><td class="r" data-l="95% の範囲">${ci}${doubt}</td><td class="r" data-l="平均 km/h">${fmt(R.speed_mean_path_kmh, 1)}</td>
        <td class="r inl" data-l="fps">${fmt(R.capture_fps, 0)}</td><td class="inl" data-l="打点">${esc(IMPACT_NAMES[R.impact_method] || R.impact_method || "")}</td><td class="r inl" data-l="ずれ px"><span class="badge ${q}">${fmt(R.rms_px, 1)}</span></td><td class="muted small">${new Date(R.mtime * 1000).toLocaleString("ja-JP")}</td>
        <td class="r"><button class="btn sm ghost" title="${R.hidden ? "一覧と集計表に戻します" : "結果のファイルは消しません。いつでも戻せます"}">${R.hidden ? "戻す" : "外す"}</button></td></tr>`);
      tr.onclick = () => go("result", { dir: R.dir });
      $("button", tr).onclick = async (e) => {
        e.stopPropagation();
        const q = await api.post("/api/results/hide", { dir: R.dir, hide: !R.hidden });
        if (!q.ok) return toast(q.error, "bad");
        toast(R.hidden ? "一覧に戻しました" : "一覧と集計表から外しました（ファイルは残してあります。「一覧から外した…件を見る」で戻せます）", "ok");
        go("list");
      };
      tb.appendChild(tr);
    }
    foldRows($("table", c), this, "smashes");
    $("#sum", c).onclick = () => Task.start("summarize", {}, (okk) => okk && openPath(App.state.out_root + "/summary.csv"), "集計表を作成");
    $("#open", c).onclick = () => openPath(App.state.out_root);
  },
};

// =====================================================================
// 研究ツール
// =====================================================================
App.views.tools = {
  title: "研究ツール",
  async render(el) {
    const grid = h(`<div class="grid2"></div>`);
    el.appendChild(grid);
    const card = (title, desc, body) => { const c = h(`<div class="card"><h2>${title}</h2><p class="desc">${desc}</p></div>`); c.appendChild(body); grid.appendChild(c); return c; };

    const ann = h(`<div class="stack"><button class="btn primary" id="go">ラベル付けを始める</button></div>`);
    card("正解ラベルを付ける", "手順 1 で選んだ区間のシャトルの位置を 1 コマずつクリックします。TrackNetV3 の学習や精度検証の正解になります。", ann);
    $("#go", ann).onclick = () => App.meta ? go("annotate") : toast("先に動画を開いてください", "bad");

    const syn = h(`<div class="stack"><div class="row">
      <div class="field"><label>初速 [m/s]</label><input class="input num" id="sp" value="80"></div>
      <div class="field"><label>fps</label><select class="input" id="fp"><option>30</option><option>60</option><option>120</option><option selected>240</option></select></div>
      <div class="field"><label>露光 [s]</label><input class="input num" id="ex" value="0"></div></div>
      <button class="btn" id="go">作って開く</button></div>`);
    card("合成データ（正解つき）", "既知の初速のシャトルが飛ぶ動画を作ります。fps や露光（ブレ）を変えて、解析がどこまで正確かを確かめられます。", syn);
    $("#go", syn).onclick = () => makeDemo(+$("#sp", syn).value, +$("#fp", syn).value, +$("#ex", syn).value);

    const low = h(`<div class="stack"></div>`);
    low.appendChild(pathField("正解ラベル（labels.csv・任意）", "low_labels", "file", { label: "CSV", pattern: "*.csv" }));
    const lowOpt = h(`<div class="row"><label><input type="checkbox" data-f="30" checked> 30fps</label><label><input type="checkbox" data-f="60" checked> 60fps</label><label><input type="checkbox" data-f="120" checked> 120fps</label>
      <label><input type="checkbox" id="blur" checked> ブレを再現</label><button class="btn" id="go">作る</button></div>`);
    low.appendChild(lowOpt);
    card("疑似低 fps 動画", "開いている高 fps の動画（例 240fps）から 30 / 60 / 120fps 版を作ります。ラベルがあれば正解も自動で付きます。", low);
    $("#go", lowOpt).onclick = () => {
      if (!App.meta) return toast("先に動画を開いてください", "bad");
      const fps = $$("[data-f]", lowOpt).filter((c) => c.checked).map((c) => +c.dataset.f);
      Task.start("lowfps", { fps, blur: $("#blur", lowOpt).checked, labels: App.state.low_labels }, (okk) => okk && openPath(App.state.out_root + "/lowfps"), "疑似低 fps 動画を作成");
    };

    const val = h(`<div class="stack"><div class="row"><div class="field"><label>合成データの本数</label><input class="input num" id="n" value="100"></div><button class="btn" id="vs" style="margin-top:20px">合成データで検証（数分）</button></div></div>`);
    val.appendChild(pathField("実データの一覧 CSV（README 参照）", "val_index", "file", { label: "CSV", pattern: "*.csv" }));
    val.appendChild(pathField("スピードガンなどの値（任意）", "val_ref", "file", { label: "CSV", pattern: "*.csv" }));
    const vd = h(`<button class="btn">実データで検証</button>`); val.appendChild(vd);
    card("精度検証", "fps ごとに初速の誤差を比べ、表・Bland–Altman 図を作ります。", val);
    $("#vs", val).onclick = () => Task.start("validate_synthetic", { n: +$("#n", val).value }, (okk) => okk && openPath(App.state.out_root + "/validation_synthetic"), "精度検証（合成データ）");
    vd.onclick = () => App.state.val_index ? Task.start("validate_dataset", { index: App.state.val_index, reference: App.state.val_ref }, (okk) => okk && openPath(App.state.out_root + "/validation"), "精度検証（実データ）") : toast("一覧 CSV を選んでください", "bad");

    const tn = h(`<div class="stack"></div>`);
    tn.appendChild(pathField("データ一覧 CSV", "exp_index", "file", { label: "CSV", pattern: "*.csv" }));
    const tnb = h(`<div class="row"><button class="btn">TrackNetV3 の形式で書き出す</button><button class="btn ghost">Colab 用ノートブックを開く</button></div>`); tn.appendChild(tnb);
    card("TrackNetV3 の学習データ", "ラベル付きの動画を撮影セッション単位で学習 / テストに分けて書き出します。学習は Google Colab で行います。", tn);
    const [b1, b2] = $$("button", tnb);
    b1.onclick = () => App.state.exp_index ? Task.start("export_tracknet", { index: App.state.exp_index }, (okk) => okk && openPath(App.state.out_root + "/tracknet_dataset"), "学習データを書き出し") : toast("一覧 CSV を選んでください", "bad");
    b2.onclick = async () => { const s = await api.get("/api/state"); openPath(s.project_root + "/notebooks"); };
  },
};

// =====================================================================
// 設定
// =====================================================================
App.views.settings = {
  title: "設定",
  async storage(card) {
    const r = await api.get("/api/storage");
    if (!r.ok) { $("#st-msg", card).textContent = r.error; return; }
    const size = (b) => b >= 1e9 ? `${fmt(b / 1e9, 1)} GB` : `${fmt(b / 1e6, 0)} MB`;
    $("#st-msg", card).innerHTML = `全部で <b>${size(r.total)}</b>。` + (r.n_audio
      ? `そのうち <b>${size(r.audio)}</b> は、解析のときに動画から取り出した音（${r.n_audio} 個）です。消しても結果は変わらず、次に解析するときに作り直されます。`
      : "消してよい音のファイルはありません。");
    $("#st-sent", card).innerHTML = r.n_uploads
      ? `ほかに、スマホなどから送った動画が <b>${r.n_uploads} 本・${size(r.uploads)}</b> あります。いらなくなったら、フォルダを開いて動画を消してください（解析した結果は残りますが、動画がないと場面は見られません）。<br>
        <span class="muted small">場所：${esc(r.uploads_dir)}</span> ${App.remote ? "" : `<button class="btn sm" id="st-open">フォルダを開く</button>`}`
      : "";
    if ($("#st-open", card)) $("#st-open", card).onclick = () => openPath(r.uploads_dir);
    if (!r.n_audio) return;
    const b = card.appendChild(h(`<button class="btn sm" style="margin-top:10px">音のファイルを消す（${size(r.audio)}）</button>`));
    b.onclick = async () => {
      if (!confirm(`解析のときに取り出した音のファイル ${r.n_audio} 個（${size(r.audio)}）を消しますか？\n元には戻せませんが、結果・コート合わせ・動画はそのまま残ります。`)) return;
      const d = await api.post("/api/storage/clear_audio");
      toast(d.ok ? `${d.n} 個（${size(d.freed)}）を消しました` : d.error, d.ok ? "ok" : "bad");
      b.remove();
      this.storage(card);
    };
  },
  async render(el) {
    const c = h(`<div class="card"><h2>保存先と詳細設定</h2><div class="stack" style="margin-top:10px"></div></div>`);
    $(".stack", c).appendChild(pathField("結果の保存先フォルダ", "out_root", "dir"));
    $(".stack", c).appendChild(pathField("上書き用の設定ファイル（YAML・任意）", "config", "file", { label: "YAML", pattern: "*.yaml" }));
    el.appendChild(c);
    this.storage(el.appendChild(h(`<div class="card"><h2>保存先の大きさ</h2><p class="desc" id="st-msg" style="margin:0">調べています…</p><p class="desc" id="st-sent" style="margin:8px 0 0"></p></div>`)));
    el.appendChild(h(`<div class="card"><h2>詳細設定について</h2>
      <p class="desc">終端速度・シャトル検出の感度などは YAML ファイルで変えます。<code>configs/default.yaml</code> は直接書き換えず、変えたい項目だけを書いたファイルを作って上で指定してください。</p>
      <pre class="mono" style="background:#f6f8fa;padding:10px;border-radius:8px;margin:0">physics:
  terminal_velocity_mps: 6.9     # シャトルの終端速度 [m/s]
detection:
  baseline:
    diff_threshold: 12           # 小さくすると薄いシャトルも拾う
  tracknet:                      # TrackNetV3 を使う場合
    repo_dir: C:/Users/Public/Claude/TrackNetV3
    tracknet_ckpt: C:/Users/Public/Claude/TrackNetV3/ckpts/TrackNet_best.pt</pre></div>`));
  },
};
