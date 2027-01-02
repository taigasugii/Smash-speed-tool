// ショットの一覧（動画 1 本のすべてのショットを、種類・初速つきで並べる。ROADMAP B5b）
"use strict";

const LOW_CONF = 0.25;  // 確かさがこれより低い初速は、平均・最高に入れない（speed_range.MIN_CONFIDENCE と同じ）

App.views.shots = {
  title: "ショットの一覧",
  crumb: () => App.meta ? App.meta.name : "",
  filter: "all",   // all か種類（smash など）
  sort: "time",    // time（時刻の順）| speed（速い順）

  async render(el) {
    if (!requireVideo(el)) return;
    const r = await api.get("/api/shots");
    const same = (a, b) => (a || "").replace(/\\/g, "/").toLowerCase() === (b || "").replace(/\\/g, "/").toLowerCase();
    const base = (p) => (p || "").replace(/\\/g, "/").split("/").pop().toLowerCase();
    const mine = r.info && (same(r.info.video, App.meta.path) || base(r.info.video) === base(App.meta.path));
    const shots = mine ? r.shots : [];
    const info = mine ? r.info : {};
    this.labels = r.labels || {};
    this.notHit = r.not_hit || null;
    this.notHitLabel = r.not_hit_label || "打球ではない";
    this.stats = r.label_stats || null;
    this.center = r.camera_center || null;
    // コート合わせは解析を始めるときだけ要る。「まとめて解析」が仮の合わせで作った一覧は、合わせる前でも見られるようにする
    const calibrated = App.calib && !App.calib.error;
    if (calibrated) this.renderStart(el, info, shots.length > 0, !!r.model, r.model_hint, r.gpu !== false);
    else if (!mine) { requireCalib(el); return; }
    if (!mine) return;
    if (info.calib_provisional || !calibrated) {
      const note = h(`<div class="callout warn" style="margin-bottom:16px"><div>${info.calib_provisional
        ? "この一覧は、プログラムが作った「仮の合わせ」で解析したものです。速さと位置は目安です。" : "この動画のコート合わせが、今は見つかりません。前に解析した一覧を出しています。"}${calibrated
        ? "コートを合わせ直したときは、「解析し直す」を押すと新しい合わせで作り直します。" : "コートの合わせを確かめると、解析し直せます。"}</div>
        ${calibrated ? "" : '<button class="btn sm" style="margin-top:8px">コートの合わせを確かめる →</button>'}</div>`);
      if (!calibrated) $("button", note).onclick = () => calibFor("shots");
      el.appendChild(note);
    }
    this.renderSummary(el, info, shots);
    this.renderExport(el, info, shots, r.files || {});
    if (r.movement) this.renderMovement(el, r.movement, r.files || {});
    if (info.footwork) this.renderFootwork(el, info, shots);
    this.renderTable(el, info, shots, r.files || {});
  },

  // ---- 動画に書き出す（シャトルの通り道・種類・初速を重ねた動画と、見どころの動画）
  renderExport(el, info, shots, files) {
    const nSmash = shots.filter((s) => s.shot_type === "smash" && s.speed_kmh != null).length;
    const dur = (info.end_s ?? App.meta.duration) - (info.start_s ?? 0);
    const card = h(`<div class="card"><h2>動画に書き出す</h2>
      <p class="desc">元の動画に、シャトルの通り道と、打ったときの種類・初速（例「スマッシュ 312 km/h」）を重ねた動画を作ります。
        「332 km/h？」のように「？」の付いた初速は、一覧で確かさが「低い」ものです。
        音も元の動画から入ります。大きい動画は 1080p に小さくして書きます。</p>
      <div class="row" style="flex-wrap:wrap;gap:12px;margin-top:8px">
        <div class="seg" id="xrng"><button data-v="all">解析した区間すべて</button><button data-v="part">区間を決める</button></div>
        <span id="xpart" class="row small hidden">
          <input class="input" id="x0" type="number" step="0.1" min="0" style="width:90px"> 秒から
          <input class="input" id="x1" type="number" step="0.1" min="0" style="width:90px"> 秒まで</span>
        <button class="btn primary" id="xgo">重ねた動画を書き出す</button>
        ${files.overlay ? '<button class="btn sm" id="xopen">できた動画を開く</button>' : ""}
        <span class="muted small" id="xeta"></span></div>
      <div class="row" style="flex-wrap:wrap;gap:12px;margin-top:14px">
        <span class="small">見どころ：</span>
        <label class="row small"><span class="nowrap">速い</span> <select class="input" id="htype" style="width:auto">
          <option value="smash">スマッシュ</option><option value="all">ショット（種類を問わない）</option></select>
          を <input class="input" id="htop" type="number" min="0" max="20" value="5" style="width:60px"> 本</label>
        <label class="row small">長いラリーを <input class="input" id="hral" type="number" min="0" max="10" value="0" style="width:60px"> 本</label>
        <button class="btn" id="hgo">見どころの動画を作る</button>
        ${files.highlights ? '<button class="btn sm" id="hopen">見どころを開く</button><button class="btn sm ghost pc-only" id="hdir">フォルダを開く</button>' : ""}
      </div>
      <p class="muted small" style="margin-top:6px">見どころは、打つ 1 秒前から 2 秒後までを 1 本ずつ切り出し、つないだ 1 本（highlights.mp4）も作ります。</p></div>`);
    if (!nSmash) $("#htype", card).value = "all";
    let part = false;
    $("#x0", card).value = fmt(info.start_s ?? 0, 1);
    $("#x1", card).value = fmt(info.end_s ?? App.meta.duration, 1);
    const upd = () => {
      $$("#xrng button", card).forEach((b) => b.classList.toggle("on", (b.dataset.v === "part") === part));
      $("#xpart", card).classList.toggle("hidden", !part);
      const len = part ? Math.max(0, +$("#x1", card).value - +$("#x0", card).value) : dur;
      // 4K 30fps の動画を 1080p で書くと、動画の長さの約 0.7 倍（IMG_5109 の 16 秒で 11 秒）
      $("#xeta", card).textContent = `目安 約 ${Math.max(1, Math.round(len * 0.7 / 60))} 分`;
    };
    $$("#xrng button", card).forEach((b) => { b.onclick = () => { part = b.dataset.v === "part"; upd(); }; });
    $("#x0", card).oninput = upd;
    $("#x1", card).oninput = upd;
    upd();
    const open = openPath;
    $("#xgo", card).onclick = () => {
      const data = { mode: "video", guess_min: (part ? Math.max(0, +$("#x1", card).value - +$("#x0", card).value) : dur) * 0.7 / 60 };
      if (part) { data.start = +$("#x0", card).value; data.end = +$("#x1", card).value; }
      Task.start("overlay", data, (okk) => { toast(okk ? "動画を書き出しました" : "書き出せませんでした（理由は画面の下に出ています）", okk ? "ok" : "bad"); Task.finished(okk, "shots", "shots", "#xopen"); },
        "速さを重ねた動画を書き出しています");
    };
    $("#hgo", card).onclick = () => {
      const top = +$("#htop", card).value || 0, rallies = +$("#hral", card).value || 0;
      if (top + rallies <= 0) return toast("本数を 1 本以上にしてください", "bad");
      Task.start("overlay", { mode: "highlights", type: $("#htype", card).value, top, rallies },
        (okk) => { toast(okk ? "見どころの動画を作りました" : "作れませんでした（理由は画面の下に出ています）", okk ? "ok" : "bad"); Task.finished(okk, "shots", "shots", "#hopen"); },
        "見どころの動画を作っています");
    };
    if (files.overlay) $("#xopen", card).onclick = () => open(files.overlay);
    if (files.highlights) $("#hopen", card).onclick = () => open(files.highlights);
    if (files.highlights_dir) $("#hdir", card).onclick = () => open(files.highlights_dir);
    el.appendChild(card);
  },

  // ---- 解析を始める
  renderStart(el, info, has, model, hint, gpu = true) {
    const dur = App.meta.duration;
    // 選手なしで動画の長さの 1.4〜2.2 倍、練習の動画（打球が多くラリーが少ない）は約 3 倍（docs/speed.md、F3d）
    const minutes = (s) => Math.max(1, Math.round(s * 2.5 / 60));
    const card = h(`<div class="card"><h2>動画の中のすべてのショットを、種類と初速つきで並べます</h2>
      <p class="desc">打った音とシャトルの向きが変わる所から打った瞬間を見つけ、1 本ずつ初速と種類（スマッシュ・クリア・ドロップなど）を出します。
        手順 2 の<b>コートの合わせ込みをそのまま使う</b>ので、動画の途中でカメラを動かしていないことが前提です。</p>
      <div class="row" style="flex-wrap:wrap;gap:12px;margin-top:8px">
        <div class="seg" id="rng"><button data-v="all">動画全体</button><button data-v="part">区間を決める</button></div>
        <span id="part" class="row small hidden">
          <input class="input" id="s0" type="number" step="0.1" min="0" style="width:90px"> 秒から
          <input class="input" id="s1" type="number" step="0.1" min="0" style="width:90px"> 秒まで</span>
        ${App.state.roi ? `<label class="row small"><input type="checkbox" id="useroi" ${info.roi ? "checked" : ""}> 手順 3 の「検出する範囲」の中だけで探す</label>` : ""}
        <label class="row small"><input type="checkbox" id="players" ${info.players ? "checked" : ""}> 選手の立ち位置も記録する（時間が延びます）</label>
        <label class="row small" id="dblrow" title="ダブルスでは、1 つのコートに 2 人ずつ追い、誰が打ったか・2 人の並び方も出します。自動は、両方のコートに 2 人ずついるときだけダブルスにします"><span class="nowrap">人数</span>
          <select class="input" id="doubles" style="height:30px;font-size:13px">
            <option value="auto">自動（ふつうは 1 対 1）</option><option value="off">1 対 1</option><option value="on">ダブルス・2 対 1（2 人いる側は 2 人とも追う）</option></select></label>
        <label class="row small" title="相手が打つ時の小さなジャンプ（構え）、動き出しまでの時間、打った後に戻るまでの時間などを、ショットごとに出します。選手の立ち位置も記録します"><input type="checkbox" id="footwork" ${info.footwork ? "checked" : ""}> 選手の動き（構え・動き出し・戻り）と、ショットの出来の目安も出す</label>
        ${model ? `<label class="row small" title="この動画のようなバドミントンの動画で練習させたシャトルの見つけ方です。打った瞬間の見落としと、ほかの物をシャトルと間違えることが減ります"><input type="checkbox" id="model" ${info.detector === "baseline" ? "" : "checked"}> 練習させた見つけ方でシャトルを探す（おすすめ${gpu ? "" : "。この PC では GPU を使えないので、時間が何倍も長くかかります"}）</label>` : ""}
      </div>
      ${model ? "" : modelHint(hint)}
      <div class="row" style="margin-top:12px"><button class="btn ${has ? "" : "primary"}" id="go">${has ? "解析し直す" : "解析を始める"}</button>
        <span class="muted small" id="eta"></span></div></div>`);
    let part = info.start_s != null || info.end_s != null;
    $("#s0", card).value = fmt(info.start_s ?? 0, 1);
    $("#s1", card).value = fmt(info.end_s ?? dur, 1);
    $("#doubles", card).value = (info.players && info.players.doubles_mode) || "auto";
    let guess = 1;          // かかる時間の目安 [分]（始めた後の「あと 〇 分」にも使う）
    const upd = () => {
      $$("#rng button", card).forEach((b) => b.classList.toggle("on", (b.dataset.v === "part") === part));
      $("#part", card).classList.toggle("hidden", !part);
      const len = part ? Math.max(0, +$("#s1", card).value - +$("#s0", card).value) : dur;
      // 選手の検出は 4K 30fps で動画の長さの約 0.4 倍（GPU。F3d）
      if ($("#footwork", card).checked) $("#players", card).checked = true;   // 動きを出すには立ち位置が要る
      const extra = ($("#players", card).checked ? len * (gpu ? 0.5 : 3) : 0)
        + (!gpu && $("#model", card) && $("#model", card).checked ? len * 5 : 0);
      $("#dblrow", card).classList.toggle("hidden", !$("#players", card).checked);
      guess = minutes(len + extra / 2.5);
      $("#eta", card).textContent = `目安 約 ${guess} 分（動画 ${fmt(len, 0)} 秒）。解析中もほかの画面は使えます。`;
    };
    $$("#rng button", card).forEach((b) => { b.onclick = () => { part = b.dataset.v === "part"; upd(); }; });
    $("#s0", card).oninput = upd;
    $("#s1", card).oninput = upd;
    $("#players", card).onchange = () => { if (!$("#players", card).checked) $("#footwork", card).checked = false; upd(); };
    $("#footwork", card).onchange = upd;
    if ($("#model", card)) $("#model", card).onchange = upd;
    upd();
    $("#go", card).onclick = () => {
      if (has && !confirm("解析し直すと、前回の一覧は置き換わります。よろしいですか？")) return;
      const data = { use_roi: !!($("#useroi", card) && $("#useroi", card).checked), players: $("#players", card).checked,
        footwork: $("#footwork", card).checked, doubles: $("#doubles", card).value,
        model: !!($("#model", card) && $("#model", card).checked), guess_min: guess };
      if (part) {
        data.start = +$("#s0", card).value;
        data.end = +$("#s1", card).value;
        if (!(data.end > data.start)) return toast("終わりの時刻を始まりより後にしてください", "bad");
      }
      Task.start("shots", data, (okk) => { toast(okk ? "解析が終わりました" : "解析できませんでした（理由は画面の下に出ています）", okk ? "ok" : "bad"); Task.finished(okk, "shots"); },
        "すべてのショットを解析しています");
    };
    el.appendChild(card);
  },

  // ---- 種類ごとの本数と速さ
  playersText(p) {
    if (!p) return "";
    if (p.error) return `選手の立ち位置は記録できませんでした（${esc(p.error)}）。`;
    const c = p.coverage || {};
    const pairs = Object.values(p.per_side || {}).some((n) => n >= 2);
    return `選手の立ち位置を記録しました（${["h", "o"].map((s) => `${this.side(s)} ${fmt(100 * (c[s] ?? 0), 0)}%`).join("・")} のコマ）。`
      + (pairs ? "ダブルスとして 2 人ずつ追いました。" : "");
  },

  // ---- ダブルス：選手ごとの本数・2 人の並び方・ローテーション・落とされた所（info.players.doubles）
  renderDoubles(el, d, sideName) {
    if (!d || !d.players || !Object.keys(d.players).length) return;
    const pct = (v) => v == null ? "—" : `${fmt(100 * v, 0)}%`;
    const who = Object.entries(d.players).map(([name, p]) => `<div class="card" style="padding:10px 14px;min-width:150px;margin:0">
        <div class="muted small">${esc(name)}（${sideName(p.side)}）</div>
        <div style="font-size:22px;font-weight:800">${p.n_shots} <span style="font-size:13px">本（ペアの ${pct(p.share_of_pair)}）</span></div>
        <div class="small">${p.max_kmh != null ? `最高 <b>${fmt(p.max_kmh, 0)}</b> km/h・` : ""}前 ${p.n_front ?? 0}・中 ${p.n_mid ?? 0}・後ろ ${p.n_back ?? 0} 本</div>
        ${p.distance_m != null ? `<div class="small muted">動いた距離 ${fmt(p.distance_m, 0)} m</div>` : ""}</div>`).join("");
    const lines = [];
    for (const [side, f] of Object.entries(d.formation || {})) {
      lines.push(`<b>${sideName(side)}の並び方</b>：前後（攻めの形）${pct(f.attack)}・横並び（守りの形）${pct(f.defence)}・移っている途中 ${pct(f.transition)}`);
    }
    for (const [side, r] of Object.entries(d.rotation || {})) {
      const part = (k, label) => k && k.n_judged ? `${label} ${k.n_in_time} / ${k.n_judged} 本${k.median_s != null ? `（${fmt(k.median_s, 1)} 秒）` : ""}` : "";
      const t = [part(r.lift, "上げた後、相手が打つまでに横並びになれた"), part(r.attack, "攻めた後、前後になれた")].filter(Boolean);
      if (t.length) lines.push(`<b>${sideName(side)}のローテーション</b>：${t.join("、")}`);
    }
    for (const [side, g] of Object.entries(d.gaps || {})) {
      if (!g.n) continue;
      const kinds = Object.values(g.by_kind).filter((k) => k.n).map((k) => `${esc(k.label)} ${k.n}`).join("・");
      lines.push(`<b>${sideName(side)}が落とされた所</b>：${g.n} 本（${kinds}）`);
    }
    const hh = d.hitters || {};
    el.appendChild(h(`<div class="card"><h2>ダブルス：誰が打ったか・2 人の並び方</h2>
      <p class="desc">選手は P1〜P4 と呼んでいます。打った人は、打った瞬間のシャトルと 2 人の位置から決めた<b>目安</b>です
        ${hh.n ? `（${hh.n} 本のうち、確かでないもの ${hh.n_low_conf ?? 0} 本。表では「？」を付けています）` : ""}。詳しい表と図はレポートにあります。</p>
      <div class="row" style="flex-wrap:wrap;gap:10px">${who}</div>
      ${lines.length ? `<ul class="small" style="margin:12px 0 0;padding-left:18px">${lines.map((l) => `<li>${l}</li>`).join("")}</ul>` : ""}</div>`));
  },

  // ---- 種類ごとの本数と速さ
  renderSummary(el, info, shots) {
    // 動画を開いたときに出しているものは、くり返さない
    const warn = warnBox([info.camera_moved && info.camera_moved.text, ...(info.video_warnings || []).filter((w) => !(App.meta.warnings || []).includes(w))]);
    if (warn) el.appendChild(warn);
    const by = info.by_type || {};
    const n = shots.length;
    const nSpeed = shots.filter((s) => s.speed_kmh != null).length;
    const range = info.start_s != null ? `${fmt(info.start_s, 1)}〜${fmt(info.end_s, 1)} 秒` : "動画全体";
    const unsure = (v) => v.max_kmh != null && v.n_reliable === 0;
    // 前の版の結果には n_reliable がない（前の決め方の数字なので、何も書かない）
    const note = !Object.values(by).some((v) => v.n_reliable != null) ? ""
      : `平均と最高は、確かな初速だけで出します${Object.values(by).some(unsure) ? "（「？」の付いた種類は、確かでない初速しかありません）" : ""}。`;
    const card = h(`<div class="card"><h2>種類ごとの本数と速さ</h2>
      <p class="desc">${range}：ショット ${n} 本（ラリー ${info.n_rallies ?? "—"} 本）、そのうち初速が出たもの ${nSpeed} 本。
        ${info.used_audio ? "打った音も使いました。" : "音がないため、シャトルの動きだけで打った瞬間を見つけました。"}
        ${this.playersText(info.players)}${note}カードを押すと、その種類だけを下の表に出します。</p>
      <div class="row" id="tiles" style="flex-wrap:wrap;gap:10px"></div>
      <div class="callout" style="margin-top:12px">種類は、初速・打ち出しの角度・打った高さ・落ちた所から<b>決まりに沿って</b>分けています。
        実際の試合の動画ではまだ確かめきれていないので、<b>目安</b>として見てください。</div>
      <div class="row small" style="margin-top:10px;gap:8px;flex-wrap:wrap"><span class="muted">スマッシュの初速をもっと正確に測るなら、打つ人の足元と落ちた所を確かめてから解析する</span>
        <button class="btn sm" id="tofast">★ いちばん速いスマッシュ へ</button></div>
      <div class="row small" style="margin-top:8px;gap:8px;flex-wrap:wrap"><span class="muted">この動画の数字を、スマホでも見やすい 1 枚のページにまとめたもの（印刷して PDF にもできます）</span>
        <button class="btn sm" id="toreport">レポートを開く</button></div></div>`);
    $("#tofast", card).onclick = () => go("fastest");
    $("#toreport", card).onclick = () => window.open("/report/shots", "_blank");
    const tiles = $("#tiles", card);
    for (const [k, v] of Object.entries(by)) {
      const t = h(`<button class="card" style="padding:10px 14px;min-width:130px;text-align:left;cursor:pointer;margin:0;${this.filter === k ? "outline:2px solid var(--primary)" : ""}">
        <div class="muted small">${esc(v.label)}</div><div style="font-size:22px;font-weight:800">${v.n} <span style="font-size:13px">本</span></div>
        <div class="small">${v.max_kmh != null ? `平均 ${fmt(v.mean_kmh, 0)} / 最高 <b>${fmt(v.max_kmh, 0)}</b> km/h${unsure(v) ? "？" : ""}` : '<span class="muted">初速なし</span>'}</div></button>`);
      t.onclick = () => { this.filter = this.filter === k ? "all" : k; go("shots"); };
      tiles.appendChild(t);
    }
    el.appendChild(card);
    this.renderDoubles(el, info.players && info.players.doubles, (s) => this.side(s));
  },

  // ---- 表
  renderTable(el, info, shots, files) {
    const types = Object.keys(info.by_type || {});
    if (this.filter !== "all" && !types.includes(this.filter)) this.filter = "all";
    const shown = shots.filter((s) => this.filter === "all" || s.shot_type === this.filter);
    if (this.sort === "speed") shown.sort((a, b) => (b.speed_kmh ?? -1) - (a.speed_kmh ?? -1));
    const sideName = (s) => s ? this.side(s) : "—";
    const fwOn = !!info.footwork && !info.footwork.error;
    const card = h(`<div class="card"><div class="row" style="margin-bottom:10px;flex-wrap:wrap;gap:8px">
        <h2 style="margin:0;flex:1 0 auto">ショット（${shown.length} 本）</h2>
        <div class="seg" id="flt"><button data-v="all">すべて</button>${types.map((k) => `<button data-v="${k}">${esc(this.labels[k] || k)}</button>`).join("")}</div>
        <div class="seg" id="srt"><button data-v="time">時刻の順</button><button data-v="speed">速い順</button></div></div>
      <p class="small" style="margin:0 0 10px">正しい種類が分かるショットは、「正しい種類」の欄か、行を押して出る詳しい所で選んでください。
        打っていない所がショットになっていたら「${esc(this.choiceLabel(this.notHit))}」を選んでください。
        選んだ種類は、解析し直しても残り、決まりの判定を良くするのに使います。<br><span id="lstat" class="muted"></span></p>
      <div style="overflow:auto;max-height:70vh"><table class="tbl tight-sm"><thead><tr><th>時刻</th><th class="not-sm">ラリー</th><th class="not-sm">打った人</th><th>種類</th>
        <th class="r">初速 km/h</th><th class="r not-sm">95% の範囲</th><th class="not-sm">確かさ</th>${fwOn ? '<th class="not-sm" title="相手が打つ時の構え（小さなジャンプ）と、動き出しまでの時間">構え・動き出し</th><th class="r not-sm" title="打点の高さ・速さ・落ちた所・打つ前の余裕から出した目安（100 点満点）">出来</th>' : ""}<th>正しい種類</th></tr></thead><tbody></tbody></table></div>
      ${files.shots ? `<p class="small" style="margin:10px 0 0"><a href="${fileUrl(files.shots)}" download="shots.csv">一覧を CSV で保存（Excel で開けます）</a></p>` : ""}</div>`);
    $$("#flt button", card).forEach((b) => { b.classList.toggle("on", b.dataset.v === this.filter); b.onclick = () => { this.filter = b.dataset.v; go("shots"); }; });
    $$("#srt button", card).forEach((b) => { b.classList.toggle("on", b.dataset.v === this.sort); b.onclick = () => { this.sort = b.dataset.v; go("shots"); }; });
    const tb = $("tbody", card);
    this.shown = shown;
    this.tbody = tb;
    this.lstat = $("#lstat", card);
    this.renderStats();
    if (!shown.length) tb.appendChild(h(`<tr><td colspan="${fwOn ? 10 : 8}" class="muted">ショットがありません。</td></tr>`));
    for (const s of shown) {
      const ci = s.speed_ci_low_kmh != null && s.speed_ci_high_kmh != null ? `${fmt(s.speed_ci_low_kmh, 0)}–${fmt(s.speed_ci_high_kmh, 0)}` : "—";
      const c = s.speed_kmh == null ? null : s.confidence;  // 初速が出なかったショットの確かさは出さない
      const conf = c == null ? '<span class="badge">—</span>' : c >= 0.7 ? '<span class="badge ok">高い</span>' : c >= 0.4 ? '<span class="badge warn">ふつう</span>' 
        : c >= LOW_CONF ? '<span class="badge warn">やや低い</span>' : '<span class="badge bad" title="平均と最高には入れていません">低い</span>';
      // スマホでは確かさの列を出さないので、低いものだけ初速の下に印を出す
      const lowSm = c != null && c < LOW_CONF ? '<div class="only-sm"><span class="badge bad">確かさ低い</span></div>' : "";
      const rally = s.rally_id != null ? `${s.rally_id}${s.index_in_rally != null ? `<span class="muted small">（${s.index_in_rally} 本目）</span>` : ""}` : "—";
      const tr = tb.appendChild(h(`<tr class="click"${s.id === this.sel ? ' style="outline:2px solid var(--primary)"' : ""}><td class="nowrap">${fmt(s.t_hit_s, 2)} s</td><td class="not-sm">${rally}</td><td class="not-sm">${sideName(s.side)}${s.hitter_id ? ` <b>${esc(s.hitter_id)}</b>${s.hitter_conf != null && s.hitter_conf < 0.75 ? '<span class="muted" title="2 人の差が小さく、確かではありません">？</span>' : ""}` : ""}</td>
        <td>${s.shot_type === "unknown" ? `<span class="muted">${esc(s.label)}</span>` : `<span class="badge info">${esc(s.label)}</span>`}</td>
        <td class="r">${s.speed_kmh != null ? `<b>${fmt(s.speed_kmh, 0)}</b>${lowSm}` : `<span class="muted" title="${esc(s.note)}">出せず</span>`}</td><td class="r not-sm">${ci}</td><td class="not-sm">${conf}</td>
        ${fwOn ? this.footworkCells(s.footwork) : ""}
        <td><select class="input truth" style="height:30px;font-size:13px"><option value="">—</option>
          ${this.truthTypes().map((k) => `<option value="${k}">${esc(this.choiceLabel(k))}</option>`).join("")}</select></td></tr>`));
      tr.dataset.id = s.id;
      const sel = $("select.truth", tr);
      sel.onclick = (e) => e.stopPropagation();  // 選ぶときに行の詳しい所は開かない
      sel.onchange = () => this.setTruth(s, sel.value);
      this.paintRow(tr, s);
      // 行を選んだら、画面を作り直さずに詳しい所だけ入れ替えて、そこへ移る
      tr.onclick = () => {
        this.sel = s.id;
        $$("tr.click", tb).forEach((x) => { x.style.outline = +x.dataset.id === s.id ? "2px solid var(--primary)" : ""; });
        this.renderDetail(host, s, true);
      };
    }
    el.appendChild(card);
    const host = el.appendChild(h(`<div></div>`));
    this.host = host;
    if (this.sel != null && shots.some((s) => s.id === this.sel)) this.renderDetail(host, shots.find((s) => s.id === this.sel), false);
  },

  // ---- 選手の動き（フットワーク）と出来の目安（smash_speed/footwork.py）
  sec(v) { return v == null ? "—" : `${fmt(v, 2)} 秒`; },
  footworkCells(f) {
    if (!f) return '<td class="muted not-sm">—</td><td class="r muted not-sm">—</td>';
    const split = f.split_step === true ? "構え ○" : f.split_step === false ? "構え ×" : "";
    const react = f.reaction_s != null ? `動き出し ${fmt(f.reaction_s, 2)} 秒` : "";
    const txt = [split, react].filter(Boolean).join("・") || "—";
    const warn = f.uncertain ? ` <span class="badge warn" title="${esc(f.uncertain_reason || "")}">確かでない</span>` : "";
    return `<td class="small not-sm">${txt}${warn}</td><td class="r not-sm">${f.quality != null ? `<b>${fmt(f.quality, 0)}</b>` : '<span class="muted">—</span>'}</td>`;
  },

  // 側（h は x < 0、o は x > 0）を、カメラから見た言葉に直す。ネットの真横から撮った動画は左・右、ほかは手前・奥、カメラの位置が分からなければ片側・反対側
  side(s) {
    const [cx, cy] = this.center || (App.calib && App.calib.camera_center) || [];
    if (cx == null) return s === "h" ? "片側" : "反対側";
    if (Math.abs(cx) < 2 && Math.abs(cy) > 3) return (s === "h") === (cy < 0) ? "左" : "右";
    return (s === "h") === (cx < 0) ? "手前" : "奥";
  },
  who(k) { return `${this.side(k[0])}の選手`; },

  // ---- 選手がどれだけ動いたか・どこにいたか（smash_speed/movement.py。「選手の立ち位置も記録する」で解析したとき）
  renderMovement(el, mv, files) {
    const ps = Object.entries(mv.players || {});
    const TOO_FAST = 7;   // 人がコートの中で出せる速さの目安 [m/s]。これより速いのは、足元の見まちがいのことが多い
    const pct = (v) => v == null ? "—" : `${fmt(100 * v, 0)}%`;
    const m = (v, d = 0) => v == null ? "—" : `${fmt(v, d)} m`;
    const top = (v) => v == null ? "—" : v > TOO_FAST ? `<span class="muted" title="人が走る速さとしては速すぎます。足元を見まちがえたコマがあるので、当てにしないでください">${fmt(v, 1)} m/秒 ？</span>` : `${fmt(v, 1)} m/秒`;
    // ダブルスは同じ側に 2 人いる
    const name = (k, p) => this.who(k) + (ps.filter(([, q]) => q.side === p.side).length > 1 ? ` ${p.player + 1}` : "");
    const longest = Math.max(0, ...ps.map(([, p]) => p.seconds || 0));
    // 見えていた時間が短い選手の距離は、もう 1 人と比べられない
    const seen = (p) => p.seconds == null ? "—" : `${p.seconds >= 60 ? `${fmt(p.seconds / 60, 1)} 分` : `${fmt(p.seconds, 0)} 秒`}${p.seconds < 0.5 * longest ? ' <span class="badge warn" title="足元が見えた時間が短いので、動いた距離はもう 1 人と比べられません。1 分あたりで見てください">短い</span>' : ""}`;
    const rows = ps.map(([k, p]) => `<tr><td>${name(k, p)}</td><td class="r">${seen(p)}</td><td class="r"><b>${m(p.distance_m)}</b></td><td class="r">${m(p.distance_per_min_m)}</td>
      <td class="r">${m(p.rally_mean_distance_m, 1)}</td><td class="r">${top(p.max_speed_mps)}</td><td class="r">${pct(p.moving_share)}</td></tr>`).join("");
    const depth = mv.depth_names || [];
    const zones = ps.filter(([, p]) => p.zones && p.zones.grid).map(([k, p]) => `<tr><td>${name(k, p)}</td>${
      p.zones.grid.map((row) => `<td class="r">${pct(row.reduce((a, b) => a + b, 0))}</td>`).join("")}<td class="r">${pct(p.zones.outside)}</td></tr>`).join("");
    el.appendChild(h(`<div class="card" id="movement"><h2>選手が動いた距離と、いた場所</h2>
      <p class="desc">足元の位置から出した<b>目安</b>です。</p>
      <div style="overflow:auto"><table class="tbl"><thead><tr><th>選手</th><th class="r" title="足元の位置が分かった時間の合計">見えていた時間</th><th class="r">動いた距離</th><th class="r">1 分あたり</th>
        <th class="r">1 ラリーあたり</th><th class="r">いちばん速い時</th><th class="r" title="1 秒に 1 m より速く動いていた時間の割合">動いていた時間</th></tr></thead><tbody>${rows}</tbody></table></div>
      ${files.movement_svg ? `<div style="max-width:720px;margin-top:14px"><b>いた場所</b><span class="muted small">（コートを上から見た図。図の左半分が${this.who("h0")}、右半分が${this.who("o0")}の側。色が濃い所ほど長くいた所、十字は平均の位置）</span>
        <img src="${fileUrl(files.movement_svg)}" alt="選手がいた場所の図" style="width:100%;margin-top:6px"></div>` : ""}
      ${zones ? `<details class="adv" style="margin-top:8px"><summary>ネットからの深さごとの割合</summary><div style="overflow:auto"><table class="tbl"><thead><tr><th>選手</th>${
        depth.map((d) => `<th class="r">${esc(d)}</th>`).join("")}<th class="r">コートの外</th></tr></thead><tbody>${zones}</tbody></table></div></details>` : ""}</div>`));
    $$("#movement table", el).forEach(stackOnPhone);
  },

  // 選手ごとのまとめ
  renderFootwork(el, info, shots) {
    const fw = info.footwork || {};
    if (fw.error) { el.appendChild(h(`<div class="card"><p class="desc">選手の動きは出せませんでした（${esc(fw.error)}）。</p></div>`)); return; }
    const who = (k) => this.who(k);
    const pct = (v) => v == null ? "—" : `${fmt(100 * v, 0)}%`;
    const rows = Object.entries(fw.players || {}).map(([k, p]) => `<tr><td>${who(k)}</td><td class="r">${p.n_shots}（確か ${p.n_certain}）</td>
      <td class="r">${pct(p.split_rate)}</td><td class="r">${this.sec(p.reaction_median_s)}</td><td class="r">${this.sec(p.prep_median_s)}</td>
      <td class="r">${this.sec(p.recovery_median_s)}</td><td class="r">${p.n_smash ? `${p.n_jump_smash} / ${p.n_smash}` : "—"}</td>
      <td class="r">${p.quality_mean != null ? fmt(p.quality_mean, 0) : "—"}</td></tr>`).join("");
    const card = el.appendChild(h(`<div class="card"><h2>ショットごとの動き方と、出来の目安</h2>
      <p class="desc">ショットごとに、打った選手が<b>相手に打たれてから自分が打つまで</b>と、<b>打った後</b>にどう動いたかを測りました。
        数字は「確かでない」としたショット（体が画面の端で切れている・立ち位置が出ていないコマが多いなど）を除いた真ん中の値です。
        構え（相手が打つ時の小さなジャンプ）や跳んだ高さは数 cm の動きなので、<b>目安</b>として見てください。</p>
      <div style="overflow:auto"><table class="tbl"><thead><tr><th>選手</th><th class="r">ショット</th>
        <th class="r" title="相手が打つ少し前〜直後に、小さく跳んで構えた割合">構えた割合</th>
        <th class="r" title="相手が打ってから、打つ所へ向かって動き出すまで。マイナスは相手が打つ前に動き出した（読んでいた）">動き出しまで</th>
        <th class="r" title="打つ所に着いてから打つまでの余裕">打つ前の余裕</th>
        <th class="r" title="打った後、そのラリーでいちばんいた所の近く（60 cm 以内）へ戻るまで">戻るまで</th>
        <th class="r">跳んで打ったスマッシュ</th><th class="r" title="100 点満点。下の表と、ショットを押した所に中身があります">出来の平均</th></tr></thead><tbody>${rows}</tbody></table></div>
      <p class="small muted" style="margin:8px 0 0">出来の目安は、種類ごとに決めた項目（打った高さ・速さ・落ちた所の深さ・打つ前の余裕）を 0〜100 点にして平均したものです。
        学習したものではなく、決まった物差しです（docs/footwork.md）。</p></div>`));
    stackOnPhone($("table", card));
  },

  // 詳しい所の、このショットの動き
  footworkDetail(f) {
    if (!f) return "";
    const yn = (v, a, b) => v === true ? a : v === false ? b : "決められませんでした";
    const q = (v) => v == null ? "—" : `${fmt(100 * v, 0)} 点`;
    const items = [
      ["相手が打つ時の構え（小さなジャンプ）", f.prev_t_hit_s == null ? "受けた球がありません（サーブ）" : yn(f.split_step,
        `あり（相手が打つ ${fmt(Math.abs(f.split_dt_s), 2)} 秒${f.split_dt_s < 0 ? "前" : "後"}、${fmt(100 * f.split_height_m, 0)} cm）`, "なし")],
      ["動き出しまで", f.reaction_s == null ? "—" : `${fmt(f.reaction_s, 2)} 秒${f.reaction_s < 0 ? "（相手が打つ前に動き出した）" : ""}`],
      ["打つまでに動いた距離・いちばん速い時", `${f.move_distance_m != null ? fmt(f.move_distance_m, 1) + " m" : "—"}・${f.move_peak_mps != null ? fmt(f.move_peak_mps, 1) + " m/秒" : "—"}`],
      ["打つ所に着いてからの余裕", this.sec(f.prep_s)],
      ["打った後、いつもの位置へ戻るまで", f.recovery_m == null ? "—" : f.recovery_s == null ? `次に相手が打つまでに戻れませんでした（${fmt(f.recovery_m, 1)} m 離れていた）` : `${this.sec(f.recovery_s)}（${fmt(f.recovery_m, 1)} m 離れていた）`],
      ["跳んで打ったか", yn(f.jump, `跳んだ${f.jump_height_m != null ? `（${fmt(100 * f.jump_height_m, 0)} cm）` : ""}`, "跳んでいない")],
    ];
    return `<div style="margin-top:12px;padding-top:10px;border-top:1px solid var(--line)"><b class="small">打った選手の動き</b>
      ${f.uncertain ? `<span class="badge warn">確かでない：${esc(f.uncertain_reason || "")}</span>` : ""}
      <table class="tbl small" style="margin-top:6px"><tbody>${items.map(([a, b]) => `<tr><td>${a}</td><td>${b}</td></tr>`).join("")}</tbody></table>
      <p class="small" style="margin:8px 0 0">出来の目安：<b>${f.quality != null ? fmt(f.quality, 0) + " 点" : "出せません（使える項目が足りない）"}</b>
        <span class="muted">（打った高さ ${q(f.q_height)}・速さ ${q(f.q_speed)}・落ちた所の深さ ${q(f.q_depth)}・打つ前の余裕 ${q(f.q_prep)}。「—」はこの種類では使わない項目）</span></p></div>`;
  },

  // ---- 種類の正解ラベル（ROADMAP B6）
  // 選べるのは 8 種類と「打球ではない」（打った瞬間の見つけ間違い）
  truthTypes() { return [...Object.keys(this.labels).filter((k) => k !== "unknown"), ...(this.notHit ? [this.notHit] : [])]; },
  choiceLabel(k) { return k === this.notHit ? this.notHitLabel : this.labels[k] || k; },

  // 正解を付けた本数と、決まりの判定が合っていた割合
  renderStats() {
    if (!this.lstat) return;
    const st = this.stats;
    const pct = (a) => a == null ? "—" : `${fmt(a * 100, 0)}%`;
    this.lstat.textContent = !st || !st.all.n ? "まだ正しい種類を選んだショットはありません。"
      : `正しい種類を選んだショット：この動画 ${st.video.n} 本・全部で ${st.all.n} 本（動画 ${st.all.n_videos} 本）。`
        + `決まりの判定が合っていた割合：この動画 ${pct(st.video.rule_accuracy)}・全部 ${pct(st.all.rule_accuracy)}。`
        + (st.all.n_not_hit ? `「${this.choiceLabel(this.notHit)}」：この動画 ${st.video.n_not_hit} 本・全部 ${st.all.n_not_hit} 本（選んだショットの ${pct(st.all.not_hit_rate)}）。` : "");
  },

  // 表の行の「正しい種類」：選んだ値と、決まりの判定と違うときの色
  paintRow(tr, s) {
    const sel = $("select.truth", tr);
    sel.value = s.truth || "";
    const not = s.truth === this.notHit;
    sel.style.borderColor = !s.truth ? "" : not ? "var(--bad)" : s.truth === s.shot_type ? "var(--ok)" : "var(--warn)";
    sel.title = !s.truth ? "" : not ? "打っていない所と選びました" : s.truth === s.shot_type ? "決まりの判定と同じ" : `決まりの判定（${this.labels[s.shot_type] || s.shot_type}）と違う`;
    tr.style.opacity = not ? "0.55" : "";
  },

  async setTruth(s, label) {
    const r = await api.post("/api/shot_label", { i: s.id, label: label || "" });
    if (!r.ok) { toast(r.error || "保存できませんでした", "bad"); return false; }
    s.truth = r.truth || null;
    this.stats = r.label_stats;
    this.renderStats();
    const tr = this.tbody && $$("tr.click", this.tbody).find((x) => +x.dataset.id === s.id);
    if (tr) this.paintRow(tr, s);
    if (this.sel === s.id && this.truthBox) this.paintTruth(s);
    return true;
  },

  // 表に出ている並び（絞り込み・並べ替えのまま）で、次のショットを選ぶ
  selectNext(s) {
    const i = (this.shown || []).findIndex((x) => x.id === s.id);
    const n = i >= 0 ? this.shown[i + 1] : null;
    if (!n) { toast("表の最後のショットです", "ok"); return; }
    this.sel = n.id;
    $$("tr.click", this.tbody).forEach((x) => { x.style.outline = +x.dataset.id === n.id ? "2px solid var(--primary)" : ""; });
    const tr = $$("tr.click", this.tbody).find((x) => +x.dataset.id === n.id);
    if (tr) tr.scrollIntoView({ block: "nearest" });
    this.renderDetail(this.host, n, true);
  },

  // 詳しい所の種類のボタン
  renderTruth(card, s) {
    const box = $("#truth", card);
    const types = this.truthTypes();
    box.innerHTML = `<div class="row" style="gap:8px;flex-wrap:wrap;align-items:center">
        <b class="small">正しい種類：</b>
        <div class="seg" id="tt">${types.map((k, i) => `<button data-v="${k}" title="キーボードの ${i + 1}">${esc(this.choiceLabel(k))}</button>`).join("")}</div>
        <button class="btn sm ghost" id="tclear">選び直す（消す）</button>
        <button class="btn sm" id="tnext">次のショットへ ▶</button>
        <label class="row small"><input type="checkbox" id="tauto" ${this.autoNext !== false ? "checked" : ""}> 選んだら次のショットへ進む</label></div>
      <p class="small muted" id="tnote" style="margin:6px 0 0"></p>`;
    this.truthBox = box;
    const pick = async (k) => {
      if (this.sel !== s.id) return;  // 次のショットを読み込んでいる間は、前のショットに付けない
      if (!(await this.setTruth(s, k))) return;
      if (k && this.autoNext !== false) this.selectNext(s);
    };
    $$("#tt button", box).forEach((b) => { b.onclick = () => pick(b.dataset.v); });
    $("#tclear", box).onclick = () => pick("");
    $("#tnext", box).onclick = () => this.selectNext(s);
    $("#tauto", box).onchange = (e) => { this.autoNext = e.target.checked; };
    this.pickTruth = pick;
    this.paintTruth(s);
  },

  paintTruth(s) {
    const box = this.truthBox;
    $$("#tt button", box).forEach((b) => b.classList.toggle("on", b.dataset.v === s.truth));
    $("#tclear", box).disabled = !s.truth;
    const rule = this.labels[s.shot_type] || s.shot_type;
    const not = this.choiceLabel(this.notHit);
    $("#tnote", box).textContent = !s.truth ? `決まりの判定は「${rule}」です。合っていればそのまま「${rule}」を、違えば正しい種類を選んでください。`
        + `打っていない所なら「${not}」を選んでください（キーボードの 1〜${this.truthTypes().length} でも選べます）。`
      : s.truth === this.notHit ? `「${not}」を選びました。種類の判定を良くするのには使わず、打った瞬間の見つけ間違いを数えるのに使います。`
      : s.truth === s.shot_type ? `決まりの判定（${rule}）と同じです。` : `決まりの判定（${rule}）と違います。`;
  },

  leave() { this.unbindKeys(); },
  unbindKeys() { if (this.keyh) { window.removeEventListener("keydown", this.keyh); this.keyh = null; } },

  // ---- 選んだ 1 本の場面と、コートを上から見た軌道（ROADMAP B5c）
  async renderDetail(host, s, scroll) {
    const v = await api.get(`/api/shot_view?i=${s.id}`);
    if (!v.ok || this.sel !== s.id) return;  // 待っている間に別の行が選ばれたら描かない
    this.unbindKeys();
    host.innerHTML = "";
    const marks = [v.hit && `<span style="color:#16a34a">●</span> が打った所`, v.land && `<span style="color:#dc2626">×</span> が落ちた所`,
      v.hitter && `<span style="color:#7c3aed">■</span> が打った人の足元`,
      v.people && v.people.length && `<span style="color:#475569">○</span> が打った瞬間の選手（${s.hitter_id ? `打ったのは ${esc(s.hitter_id)}` : "P1〜P4"}）`].filter(Boolean);
    const card = h(`<div class="card"><h2>${fmt(s.t_hit_s, 2)} 秒の${esc(s.label)}${s.speed_kmh != null ? `（${fmt(s.speed_kmh, 0)} km/h）` : ""}</h2>
      <p class="desc"><span class="not-sm">左</span><span class="only-sm inl">上</span>は打った少し後の場面です。<span style="color:#ea580c">○</span> は見つけたシャトル（<span style="color:#ea580c">●</span> がこのコマ）、<span style="color:#2563eb">線</span> は計算した飛び方
        （<span style="color:#2563eb">●</span> がこのコマの時刻の位置）です。「▶ 再生」（キーボードのスペース）で、打つ 0.8 秒前から次の打球までを
        動画として繰り返し見られます。速さはゆっくりにもできます。止めている間は、下のボタンかキーボードの ← → でコマを前後に送れます。
        <span class="not-sm">右</span><span class="only-sm inl">その下</span>はコートを上から見た図${marks.length ? `で、${marks.join("、")}です` : "です"}。
        ${s.speed_kmh != null ? "" : (s.note || "").includes("人の打てない所") ? "<b>打った所がコートのはるか外や床の下と計算され、速さも大きくずれているので、初速・打った所・飛び方の線は出していません。</b>"
          : "このショットは初速が出せなかったので、飛び方の線はありません。"}
        いちばん下で、このショットの正しい種類を選べます（キーボードの数字でも選べます）。</p>
      <div class="row" style="gap:12px;align-items:flex-start;flex-wrap:wrap">
        <div style="flex:3;min-width:min(320px, 100%)"><div id="scene" style="position:relative"></div><div id="step"></div></div>
        <div id="top" style="flex:1;min-width:240px"></div></div>
      ${this.footworkDetail(s.footwork)}
      <div id="truth" style="margin-top:12px;padding-top:10px;border-top:1px solid var(--line)"></div></div>`);
    this.sceneKey = null;
    if (v.frame != null && v.image_size) this.renderScene(card, v, s);
    this.renderTruth(card, s);
    this.keyh = (e) => {
      // 入力欄（スライダーも）の上では、その欄の動きに任せる
      if (!card.isConnected || ["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName) || e.ctrlKey || e.altKey || e.metaKey) return;
      const n = /^[1-9]$/.test(e.key) ? +e.key - 1 : -1;
      const types = this.truthTypes();
      if (n >= 0 && n < types.length) { this.pickTruth(types[n]); e.preventDefault(); return; }
      if (this.sceneKey) this.sceneKey(e);
    };
    window.addEventListener("keydown", this.keyh);
    // 上から見た図：コートの座標 [m]（x が長い方向）。少し余白をとる
    const xs = v.court.flat().map((p) => Math.abs(p[0])), ys = v.court.flat().map((p) => Math.abs(p[1]));
    const X = Math.max(...xs) + 0.6, Y = Math.max(...ys) + 0.6, sw = 0.05;
    const pathTop = v.path.map((p) => `${p[0]},${-p[1]}`).join(" ");
    $("#top", card).innerHTML = `<svg viewBox="${-X} ${-Y} ${2 * X} ${2 * Y}" style="width:100%;background:#e8f3ea;border-radius:6px">
      ${v.court.map(([a, b]) => `<line x1="${a[0]}" y1="${-a[1]}" x2="${b[0]}" y2="${-b[1]}" stroke="#fff" stroke-width="${sw}"/>`).join("")}
      <line x1="0" y1="${-Y + 0.3}" x2="0" y2="${Y - 0.3}" stroke="#334155" stroke-width="${sw * 1.5}" stroke-dasharray="0.15 0.1"/>
      ${pathTop ? `<polyline points="${pathTop}" fill="none" stroke="#2563eb" stroke-width="${sw * 1.6}"/>` : ""}
      ${(v.people || []).map((p) => `<circle cx="${p.x}" cy="${-p.y}" r="0.22" fill="none" stroke="#475569" stroke-width="${sw * 1.4}"/><text x="${p.x + 0.3}" y="${-p.y + 0.15}" font-size="0.45" fill="#334155">${esc(p.id)}</text>`).join("")}
      ${v.hitter ? `<rect x="${v.hitter[0] - 0.15}" y="${-v.hitter[1] - 0.15}" width="0.3" height="0.3" fill="#7c3aed"/>` : ""}
      ${v.hit ? `<circle cx="${v.hit[0]}" cy="${-v.hit[1]}" r="0.18" fill="#16a34a"/>` : ""}
      ${v.land ? `<path d="M${v.land[0] - 0.18},${-v.land[1] - 0.18}l0.36,0.36m0,-0.36l-0.36,0.36" stroke="#dc2626" stroke-width="${sw * 1.6}"/>` : ""}</svg>
      ${v.hit ? `<p class="small muted" style="margin:6px 0 0">打った高さ ${fmt(v.hit[2], 2)} m${v.land ? `・ネットから落ちた所まで ${fmt(Math.abs(v.land[0]), 1)} m` : ""}</p>` : ""}`;
    host.appendChild(card);
    if (scroll) card.scrollIntoView({ behavior: "smooth", block: "start" });
  },

  // 場面：コマの画像に、元の画像の大きさの座標で SVG を重ねる。コマは前後に送れる
  renderScene(card, v, s) {
    const [W, H] = v.image_size;
    const frames = v.frames && v.frames.length ? v.frames : [[v.frame, null, null, null]];
    let k = Math.max(0, frames.findIndex((f) => f[0] === v.frame));
    const line = v.path_px.filter((p) => p).map((p) => p.join(",")).join(" ");
    const scene = $("#scene", card);
    scene.innerHTML = `<img style="width:100%;display:block;border-radius:6px;background:#0f172a;aspect-ratio:${W}/${H}">
      <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" style="position:absolute;inset:0;width:100%;height:100%">
        ${line ? `<polyline points="${line}" fill="none" stroke="#2563eb" stroke-width="${W / 300}" opacity=".9"/>` : ""}
        ${v.detections.map(([, x, y]) => `<circle cx="${x}" cy="${y}" r="${W / 250}" fill="none" stroke="#ea580c" stroke-width="${W / 600}"/>`).join("")}
        <circle id="now-det" r="${W / 200}" fill="#ea580c" stroke="#fff" stroke-width="${W / 800}" class="hidden"/>
        <circle id="now-fit" r="${W / 260}" fill="#2563eb" stroke="#fff" stroke-width="${W / 800}" class="hidden"/></svg>`;
    const step = $("#step", card);
    step.innerHTML = `<div class="row" style="gap:8px;margin-top:8px;flex-wrap:wrap">
        <button class="btn sm" id="prev">◀ 前のコマ</button><button class="btn sm" id="next">次のコマ ▶</button>
        <button class="btn sm primary" id="play">▶ 再生</button>
        <select id="speed" title="再生の速さ"><option value="1">ふつうの速さ</option><option value="0.5">1/2 の速さ</option>
          <option value="0.25">1/4 の速さ</option></select>
        <label class="row small" style="gap:4px"><input type="checkbox" id="auto"> 開いたら再生する</label>
        <button class="btn sm ghost" id="hit">打った瞬間へ</button>
        <input type="range" id="sl" min="0" max="${frames.length - 1}" value="${k}" style="flex:1;min-width:120px">
        <span class="small muted" id="when" style="min-width:150px"></span></div>`;
    const img = $("img", scene), sl = $("#sl", step);
    // 計算した飛び方の、その時刻の画像の上の位置（path_t の間を直線でつなぐ）
    const fitAt = (t) => {
      const T = v.path_t || [];
      if (t == null || T.length < 2 || t < T[0] || t > T[T.length - 1]) return null;
      let j = 1;
      while (j < T.length - 1 && T[j] < t) j++;
      const a = v.path_px[j - 1], b = v.path_px[j];
      if (!a || !b) return null;
      const r = T[j] > T[j - 1] ? (t - T[j - 1]) / (T[j] - T[j - 1]) : 0;
      return [a[0] + r * (b[0] - a[0]), a[1] + r * (b[1] - a[1])];
    };
    const put = (el, p) => { el.classList.toggle("hidden", !p); if (p) { el.setAttribute("cx", p[0]); el.setAttribute("cy", p[1]); } };
    const show = (i) => {
      k = Math.min(frames.length - 1, Math.max(0, i));
      const [f, t, x, y] = frames[k];
      img.src = frameUrl(f, 1280);
      sl.value = k;
      put($("#now-det", scene), x != null ? [x, y] : null);
      put($("#now-fit", scene), fitAt(t));
      const dt = t != null ? t - s.t_hit_s : null;
      $("#when", step).textContent = t == null ? `コマ ${f}`
        : `${fmt(t, 2)} 秒（${dt < -0.0005 ? `打つ ${fmt(-dt, 2)} 秒前` : `打ってから ${fmt(dt, 2)} 秒`}）${x == null ? "・シャトルは見つからず" : ""}`;
      $("#prev", step).disabled = k === 0;
      $("#next", step).disabled = k === frames.length - 1;
    };
    // 再生：コマの画像を時刻どおりの間隔で順に出す（読み込みが遅いときは、読めるまで待ってから次へ）。
    // 終わりまで行ったら少し止めて最初から繰り返す。fps の高い動画は、間引いて 1 秒に 30 コマほどにする
    const pref = (k2, d) => { try { return localStorage.getItem(k2) ?? d; } catch { return d; } };
    const save = (k2, val) => { try { localStorage.setItem(k2, val); } catch { /* 保存できなくても動く */ } };
    const speedSel = $("#speed", step), auto = $("#auto", step), playBtn = $("#play", step);
    speedSel.value = pref("shots.playSpeed", "0.5");
    auto.checked = pref("shots.autoPlay", "1") === "1";
    speedSel.onchange = () => save("shots.playSpeed", speedSel.value);
    auto.onchange = () => save("shots.autoPlay", auto.checked ? "1" : "0");
    const ts = frames.map((f) => f[1]).filter((t) => t != null);
    const fpsEst = ts.length > 1 ? (ts.length - 1) / Math.max(1e-6, ts[ts.length - 1] - ts[0]) : 30;
    const stride = Math.max(1, Math.round(fpsEst / 30));
    let playing = 0;  // 再生のたびに増やし、古い再生の続きを止める
    const loaded = () => (img.complete ? Promise.resolve() : new Promise((r) => { img.onload = img.onerror = () => r(); }));
    const stop = () => { playing++; playBtn.textContent = "▶ 再生"; };
    const play = async () => {
      const id = ++playing;
      playBtn.textContent = "■ 止める";
      if (k >= frames.length - 1) k = 0;
      while (id === playing && card.isConnected) {
        const t0 = performance.now(), ta = frames[k][1];
        show(k);
        await loaded();
        if (id !== playing || !card.isConnected) return;
        const end = k >= frames.length - 1;
        const nk = end ? 0 : Math.min(frames.length - 1, k + stride);
        const tb = frames[nk][1];
        const wait = end ? 700 : (ta != null && tb != null ? (tb - ta) * 1000 / +speedSel.value : 33);
        await new Promise((r) => setTimeout(r, Math.max(0, wait - (performance.now() - t0))));
        if (id !== playing) return;
        k = nk;
      }
    };
    // 押した後にボタンに残る選択を外す（スペースでボタンがもう一度押されて、すぐ止まらないように）
    playBtn.onclick = () => { playBtn.blur(); if (playBtn.textContent.startsWith("■")) stop(); else play(); };
    $("#prev", step).onclick = () => { stop(); show(k - 1); };
    $("#next", step).onclick = () => { stop(); show(k + 1); };
    sl.oninput = () => { stop(); show(+sl.value); };
    $("#hit", step).onclick = () => {
      stop();
      let best = 0;
      frames.forEach((f, i) => { if (f[1] != null && Math.abs(f[1] - s.t_hit_s) < Math.abs((frames[best][1] ?? 1e9) - s.t_hit_s)) best = i; });
      show(best);
    };
    // ← → はコマ送り、スペースは再生と停止（キーの受け取りは renderDetail がまとめてする）
    this.sceneKey = (e) => {
      if (e.key === "ArrowLeft") { stop(); show(k - 1); e.preventDefault(); }
      if (e.key === "ArrowRight") { stop(); show(k + 1); e.preventDefault(); }
      if (e.key === " ") { playBtn.click(); e.preventDefault(); }
    };
    show(k);
    // カードが画面に入ってから始める（renderDetail はこの後でカードを付ける）
    if (auto.checked) setTimeout(() => { if (card.isConnected) { k = 0; play(); } }, 0);
  },
};

// 記録の推移（動画をまたいだ日ごとの最高・平均の速さと、種類の割合。ROADMAP C4 の history.html を画面で開く）
App.views.history = {
  title: "記録の推移",
  async render(el) {
    const card = h(`<div class="card"><div class="row" style="margin-bottom:10px;flex-wrap:wrap;gap:8px">
        <h2 style="margin:0;flex:1">日ごとの記録</h2>
        <button class="btn sm" id="redo">作り直す</button><button class="btn sm" id="tab">別のタブで開く</button></div>
      <p class="desc">出力先にある「ショットの一覧」の結果をすべて集めて、撮った日ごとのスマッシュの速さ（最高・平均）と、
        ショットの種類の割合の変わり方をまとめます。「基礎打ちの解析」の結果は、練習の種類ごとのテンポ・続いた本数・ばらつきの推移と、
        月ごとのまとめ（練習の回数・時間・前の月との差）にします。新しく解析したら「作り直す」を押してください。</p>
      <p class="small muted" id="hmsg">集めています…</p>
      <details class="small hidden" id="hskip" style="margin-bottom:10px"><summary></summary><ul style="margin:6px 0 0;padding-left:1.4em"></ul></details>
      <iframe id="hframe" title="記録の推移" style="width:100%;height:75vh;border:1px solid var(--line);border-radius:6px;background:#fff" class="hidden"></iframe></div>`);
    el.appendChild(card);
    const make = async () => {
      $("#hmsg", card).textContent = "集めています…";
      const r = await api.post("/api/history");
      if (!r.ok) { $("#hmsg", card).textContent = r.error || "まとめられませんでした"; return; }
      const any = r.n_days || r.n_drills;
      $("#hmsg", card).textContent = any
        ? [r.n_days ? `ショットの一覧 ${r.n_days} 日分（動画 ${r.n_videos} 本）` : "",
           r.n_drills ? `基礎打ち ${r.n_drills} 回（${r.n_drill_months} か月）` : ""].filter(Boolean).join("と") + "をまとめました。"
          + (r.n_recounted ? `続いた打ち合いの数え方が新しくなったので、前の基礎打ち ${r.n_recounted} 回も、今の数え方でまとめ直しました。` : "")
        : "まだ「ショットの一覧」や「基礎打ちの解析」で解析した動画がありません。解析すると、ここに記録の推移が出ます。";
      const skip = r.skipped || [], sk = $("#hskip", card);
      sk.classList.toggle("hidden", !skip.length);
      $("summary", sk).textContent = `入れなかった記録 ${skip.length} か所（押すと理由が出ます）`;
      $("ul", sk).innerHTML = skip.map((x) => `<li><span class="mono" style="overflow-wrap:anywhere">${esc(x.where)}</span>：${esc(x.reason)}</li>`).join("");
      const f = $("#hframe", card);
      f.classList.toggle("hidden", !any);
      if (any) f.src = `/report/history?t=${Date.now()}`;
    };
    $("#redo", card).onclick = make;
    $("#tab", card).onclick = () => window.open("/report/history", "_blank");
    await make();
  },
};
