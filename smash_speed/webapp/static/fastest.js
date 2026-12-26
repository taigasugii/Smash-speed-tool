// いちばん速いスマッシュを探す（① 候補を自動で探す → ② 上位の打つ人・着地点を確認 → ③ 詳しく解析して速い順）
"use strict";

App.views.fastest = {
  title: "いちばん速いスマッシュを探す",
  crumb: () => App.meta ? App.meta.name : "",
  filter: "smash",
  editing: null,
  moved: false,            // ② で動かした後、まだ「この位置で決定」を押していない
  unsaved() { return !!this.editing && this.moved; },
  /** スマッシュらしいのに、まだ詳しく解析していない候補。 */
  rest() { return this.cands.filter((c) => c.status === "ok" && (c.smash_like || c.too_fast) && !c.result); },

  async render(el) {
    if (!requireVideo(el) || !requireCalib(el)) return;
    this.el = el;
    if (!App.landmarks) App.landmarks = await api.get("/api/landmarks");
    const r = await api.get("/api/batch");
    const same = (a, b) => (a || "").replace(/\\/g, "/").toLowerCase() === (b || "").replace(/\\/g, "/").toLowerCase();
    const base = (p) => (p || "").replace(/\\/g, "/").split("/").pop().toLowerCase();
    const cands = r.info && (same(r.info.video, App.meta.path) || base(r.info.video) === base(App.meta.path)) ? r.candidates : [];
    this.cands = cands;
    const minutes = Math.max(1, Math.round(App.meta.duration * 0.9 / 60));

    // ---- 説明と ① 候補探し
    const intro = h(`<div class="card"><h2>動画の中のスマッシュをまとめて解析し、いちばん速いものを探します</h2>
      <div class="steps-intro" style="margin-top:10px">
        <div class="s"><span class="n">①</span><b>候補を自動で探す</b><span class="muted small">打球音の直後に飛んだシャトルを探し、だいたいの初速を出します（目安 約 ${minutes} 分）</span></div>
        <div class="s"><span class="n">②</span><b>上位の候補を確認</b><span class="muted small">速そうな候補の「打つ人の足元」「着地点」を確認します（推定値が入っています）</span></div>
        <div class="s"><span class="n">③</span><b>詳しく解析して並べる</b><span class="muted small">確認した値で解析し、速い順に並べます（1 本 5〜30 秒）</span></div>
      </div>
      <div class="callout" style="margin-top:12px">手順 2 の<b>コートの合わせ込みをそのまま使います</b>。動画の途中でカメラを動かしていないことが前提です。
        ①のだいたいの初速は、打つ人と着地点を推定して出しているため <b>±30% ほどずれる</b>ことがあります（速そうな 8 個と、だいたいの推定では速さが決まらないものを、最初から選んでおきます）。順位は ③ の結果で決めてください。</div>
      <div class="row" style="margin-top:12px"><button class="btn ${cands.length ? "" : "primary"}" id="find">${cands.length ? "候補を探し直す" : "① 候補を探す"}</button>
        ${App.state.roi ? `<label class="row small"><input type="checkbox" id="useroi" ${r.info && r.info.roi ? "checked" : ""}> 手順 3 の「検出する範囲」の中だけで探す（選手の動きと間違えやすい動画で）</label>` : ""}
        <label class="row small"><input type="checkbox" id="players" ${r.info && r.info.players && !r.info.players.error ? "checked" : ""}> 打つ人の足元を、選手の立ち位置から入れる（時間が延びます）</label>
        ${cands.length ? `<span class="muted small">前回の結果：打球音 ${cands.length} 個のうち、シャトルの軌道が見つかったもの ${cands.filter((c) => c.status === "ok").length} 個</span>` : ""}</div>
      <div class="row small" style="margin-top:10px;gap:8px;flex-wrap:wrap"><span class="muted">スマッシュ以外（クリア・ドロップ・ロブなど）も含めて、すべての球の種類と速さを並べて見るなら</span>
        <button class="btn sm" id="toshots">▤ ショットの一覧 へ</button></div></div>`);
    $("#toshots", intro).onclick = () => go("shots");
    el.appendChild(intro);
    $("#find", intro).onclick = () => {
      if (cands.some((c) => c.confirmed || c.result) && !confirm("探し直すと、確認した打つ人・着地点と詳しい解析の結果が消えます。よろしいですか？")) return;
      const useRoi = !!($("#useroi", intro) && $("#useroi", intro).checked);
      const players = $("#players", intro).checked;
      Task.start("batch_find", { select: 8, use_roi: useRoi, players, guess_min: minutes }, (okk) => { if (okk) toast("候補を探し終わりました", "ok"); Task.finished(okk, "fastest"); }, "スマッシュの候補を探しています");
    };
    if (!cands.length) return;

    this.renderRanking(el);
    this.editorHost = h(`<div></div>`);
    el.appendChild(this.editorHost);
    this.renderList(el);
    if (this.editing) this.openEditor(this.editing);
  },

  // ---- ③ の結果（速い順）
  renderRanking(el) {
    // 音のずれ・落ちる速さの分は、同じ動画のスマッシュをみな同じ向きにずらすので、比べるときは入れない範囲（same_*）を使う
    const low = (r) => r.same_low_kmh ?? r.ci_low_kmh, high = (r) => r.same_high_kmh ?? r.ci_high_kmh;
    const overlap = (a, b) => Number.isFinite(low(a)) && Number.isFinite(high(b)) ? low(a) <= high(b) : true;
    const stale = this.cands.filter((c) => c.stale);        // 位置やコート合わせを直した後、まだ解析していない
    const all = this.cands.filter((c) => c.result && c.result.kmh != null && !c.stale);
    const done = all.filter((c) => c.result.kmh <= MAX_KMH).sort((a, b) => b.result.kmh - a.result.kmh);
    const odd = all.filter((c) => c.result.kmh > MAX_KMH).sort((a, b) => b.result.kmh - a.result.kmh);
    const failed = this.cands.filter((c) => c.result && c.result.error && !c.stale);
    if (!done.length && !failed.length && !odd.length && !stale.length) return;
    const top = done[0];
    // 95% の範囲が広い（初速の 4 割より広い）結果は、たまたま大きく出ただけのことがある
    const isWide = (R) => resultDoubt(R) === "wide";
    const sure = top && isWide(top.result) ? done.find((c) => !isWide(c.result)) : null;
    // 解析していない候補のうち、だいたいの初速の誤差（±30% ほど）を見ると 1 位に届くかもしれないもの
    const rest = this.rest(), best = sure || top;
    const reach = rest.filter((c) => !best || c.too_fast || (c.rough_kmh ?? 0) * 1.3 >= best.result.kmh), toAdd = reach.filter((c) => !c.selected);
    const nDone = this.cands.filter((c) => c.result).length;
    const restText = !rest.length ? "スマッシュらしい候補は、すべて解析しました。"
      : `スマッシュらしい候補があと <b>${rest.length} 個</b>、まだ解析していません。`
        + (!reach.length ? "だいたいの初速の誤差を見ても、1 位に届きそうなものはありません。調べたいものがあれば、下の一覧で「詳しく解析する」に印を付けてください。"
          : `そのうち ${reach.length} 個は、1 位より速いかもしれません。`
            + (toAdd.length ? `<div class="row" style="margin-top:8px"><button class="btn sm" id="more">その ${toAdd.length} 個に印を付ける</button><span class="muted small">付けた後、下の「③」を押すと解析します。1 個ずつ選ぶときは、下の一覧で「詳しく解析する」に印を付けます。</span></div>`
              : "もう印が付いているので、下の「③」を押すと解析します。"));
    const card = h(`<div class="card"><h2>③ 詳しく解析した結果（速い順）</h2>
      ${top ? `<div class="hero-num" style="margin:8px 0 12px"><span class="muted small">いちばん速いスマッシュ</span>
        <div style="font-size:30px;font-weight:800">${fmt(top.result.kmh, 1)} <span style="font-size:16px">km/h</span>
        <span class="muted" style="font-size:14px;font-weight:600">${fmt(top.t_onset, 2)} 秒のスマッシュ（95% の範囲 ${fmt(top.result.ci_low_kmh, 0)}〜${fmt(top.result.ci_high_kmh, 0)} km/h）</span></div>
        ${isWide(top.result) ? `<div class="callout warn" style="margin-top:8px">この 1 位は<b>はっきりしない値</b>です（95% の範囲が広く、実際はもっと遅いかもしれません）。${sure
          ? `範囲が狭い結果の中では、<b>${fmt(sure.t_onset, 2)} 秒の ${fmt(sure.result.kmh, 1)} km/h</b>（${fmt(sure.result.ci_low_kmh, 0)}〜${fmt(sure.result.ci_high_kmh, 0)} km/h）がいちばん速いです。`
          : "ほかの結果も範囲が広いので、「確認する」で打つ人の足元・着地点を直してから、もう一度 ③ を押してください。"}</div>` : ""}</div>` : ""}
      ${stale.length ? `<div class="callout warn" style="margin-bottom:10px"><b>直した後、まだ解析していない候補（順位から外しています）</b>：${stale.map((c) =>
        `${fmt(c.t_onset, 2)} 秒${c.result.kmh != null ? `（直す前は ${fmt(c.result.kmh, 0)} km/h）` : ""}`).join("、")}。下の「③」をもう一度押すと、直した値で解析します。</div>` : ""}
      <div style="overflow:auto"><table class="tbl ${done.length ? "" : "hidden"}"><thead><tr><th>順位</th><th></th><th>時刻</th><th class="r">初速 km/h</th><th class="r">95% の範囲</th><th class="r">コマ</th><th class="r">ずれ px</th><th>打つ人・着地点</th><th></th></tr></thead><tbody></tbody></table></div>
      ${top && done[1] && overlap(top.result, done[1].result) ? `<div class="callout warn" style="margin-top:10px">1 位と 2 位は、<b>差が誤差の範囲内</b>で、どちらが速いかははっきりしません（${fmt(top.t_onset, 2)} 秒と ${fmt(done[1].t_onset, 2)} 秒）。</div>` : ""}
      ${odd.length ? `<div class="callout bad" style="margin-top:10px"><b>ありえない速さになった候補（順位から外しました）</b>：${odd.map((c) => `${fmt(c.t_onset, 2)} 秒（${fmt(c.result.kmh, 0)} km/h）`).join("、")}。
        打つ人の足元・着地点がずれているか、使えたコマが少ない可能性があります。下の一覧の「確認する」で見直してから、もう一度 ③ を押してください。</div>` : ""}
      <div class="callout" id="rest" style="margin-top:10px">${top ? `この順位は、<b>詳しく解析した ${nDone} 個の中</b>でのものです。` : ""}${restText}</div>
      ${failed.length ? `<p class="muted small" style="margin:8px 0 0">解析できなかった候補 ${failed.length} 個：${failed.map((c) => `${fmt(c.t_onset, 2)} 秒（${esc(c.result.error)}）`).join("、")}</p>` : ""}</div>`);
    const tb = $("tbody", card);
    done.forEach((c, k) => {
      const R = c.result, q = R.rms_px > 10 ? "bad" : R.rms_px > 4 ? "warn" : "ok";
      const ci = R.ci_low_kmh != null && Number.isFinite(R.ci_low_kmh) ? `${fmt(R.ci_low_kmh, 0)}–${fmt(R.ci_high_kmh, 0)}` : "—";
      const tr = h(`<tr><td><b>${k + 1}</b></td><td>${c.thumb_path ? `<img src="${fileUrl(c.thumb_path)}" style="width:120px;border-radius:6px;display:block">` : ""}</td>
        <td style="white-space:nowrap">${fmt(c.t_onset, 2)} 秒</td><td class="r"><b>${fmt(R.kmh, 1)}</b></td><td class="r">${ci}${isWide(R) ? '<br><span class="badge warn">幅が広い</span>' : ""}</td><td class="r">${R.n_frames ?? "—"}</td>
        <td class="r"><span class="badge ${q}">${fmt(R.rms_px, 1)}</span></td><td>${R.confirmed ? '<span class="badge ok">確認済み</span>' : '<span class="badge warn">推定のまま</span>'}</td>
        <td><button class="btn sm">詳しく見る</button></td></tr>`);
      $("button", tr).onclick = () => go("result", { dir: R.dir });
      tb.appendChild(tr);
    });
    if ($("#more", card)) $("#more", card).onclick = async () => {
      const r = await api.post("/api/batch/update", { updates: toAdd.map((c) => ({ id: c.id, selected: true })) });
      if (!r.ok) return toast(r.error, "bad");
      toast(`${toAdd.length} 個に印を付けました。下の「③」を押すと解析します`, "ok");
      await go("fastest");
      await Promise.all($$("#content img").map((i) => i.decode().catch(() => {})));      // 写真が出そろうまで、ボタンの位置が決まらない
      if (App.current === "fastest" && $("#run")) $("#run").scrollIntoView({ block: "center" });
    };
    stackOnPhone($("table", card));
    el.appendChild(card);
  },

  // ---- ①の候補の一覧と ②
  renderList(el) {
    const all = this.cands.slice().sort((a, b) => (b.rough_kmh ?? -1) - (a.rough_kmh ?? -1));
    const shown = all.filter((c) => this.filter === "all" ? true : this.filter === "ok" ? c.status === "ok" : c.status === "ok" && (c.smash_like || c.too_fast || c.selected));
    const card = h(`<div class="card"><div class="row" style="margin-bottom:10px;flex-wrap:wrap;gap:8px">
        <h2 style="margin:0;flex:1">① 見つかった候補（だいたいの初速が速い順）</h2>
        <div class="seg" id="flt"><button data-v="smash">スマッシュらしいもの</button><button data-v="ok">軌道が見つかったもの</button><button data-v="all">すべての打球音</button></div></div>
      <p class="desc">「詳しく解析する」に印をつけた候補だけを ③ で解析します。<b>確認する</b>を押すと、打つ人の足元と着地点を動画の上で確かめて直せます。
        ${this.cands.some((c) => c.too_fast) ? "だいたいの初速が「？」のものは、本当に速い球か、見つけ間違いかを ③ で確かめます。" : ""}</p>
      <p class="desc">見たいスマッシュがここにないときは、上を「軌道が見つかったもの」に切り替えて印を付けます。それでもないときは、<button class="btn sm" id="byhand">スマッシュを選ぶ</button> で動画の中の場所を決めて、1 本だけ解析できます。</p>
      <div style="overflow:auto"><table class="tbl"><thead><tr><th>詳しく<br>解析する</th><th></th><th>時刻</th><th class="r">だいたいの<br>初速 km/h</th><th>状態</th><th></th></tr></thead><tbody></tbody></table></div>
      <div class="row" style="margin-top:14px;flex-wrap:wrap"><button class="btn primary big" id="run"></button><button class="btn sm" id="again">済んだものもやり直す</button>
        <span class="muted small"><span id="eta"></span><span id="off"></span>打つ人・着地点を確認していない候補は、推定値のまま解析します。</span></div></div>`);
    $("#byhand", card).onclick = () => go("clip");
    $$("#flt button", card).forEach((b) => { b.classList.toggle("on", b.dataset.v === this.filter); b.onclick = () => { this.filter = b.dataset.v; go("fastest"); }; });
    // 印を付けたときは、画面を作り直さずに本数だけ直す
    const count = () => {
      const sel = this.cands.filter((c) => c.selected && c.status === "ok"), n = sel.filter((c) => !c.result || c.stale).length, old = sel.length - n;
      $("#run", card).disabled = !n;
      $("#run", card).textContent = n || !old ? `③ 選んだ ${n} 個を詳しく解析する` : "③ 選んだ候補はどれも解析済みです";
      $("#again", card).classList.toggle("hidden", !old);
      $("#eta", card).textContent = (n ? `目安 ${minutesText(n * 20 / 60)}。` : "") + (n && old ? `ほかの ${old} 個は解析済みです。` : "");
      const off = this.rest().filter((c) => !c.selected).length;
      $("#off", card).textContent = off ? `印のないスマッシュらしい候補 ${off} 個は、解析しません。` : "";
    };
    count();
    const tb = $("tbody", card);
    if (!shown.length) tb.appendChild(h(`<tr><td colspan="6" class="muted">この絞り込みでは候補がありません。上の切り替えで「軌道が見つかったもの」を選んでください。</td></tr>`));
    for (const c of shown) {
      const st = c.status !== "ok" ? `<span class="badge">${esc(c.note || "シャトルが見つからない")}</span>`
        : [c.confirmed ? '<span class="badge ok">確認済み</span>' : "", c.too_fast ? '<span class="badge warn">速さは詳しく解析して確かめる</span>' : c.doubtful ? `<span class="badge bad" title="${esc(c.note)}">推定が怪しい</span>` : "",
          c.too_fast ? "" : c.smash_like ? '<span class="badge info">スマッシュらしい</span>' : '<span class="badge">スマッシュ以外かも</span>',
          !c.confirmed && c.hitter_source === "players" ? '<span class="badge" title="打った時の選手の立ち位置を、打つ人の足元に入れました">足元は選手の位置から</span>' : "",
          c.stale ? '<span class="badge warn">直した後の解析がまだ</span>'
            : c.result && c.result.kmh != null ? `<span class="badge ok">解析済み ${fmt(c.result.kmh, 0)} km/h</span>` : "",
          c.doubtful ? `<div class="muted small">${esc(c.note)}</div>` : ""].join(" ");
      const tr = h(`<tr><td><input type="checkbox" ${c.selected ? "checked" : ""} ${c.status === "ok" ? "" : "disabled"}></td>
        <td>${c.thumb_path ? `<img src="${fileUrl(c.thumb_path)}" style="width:160px;border-radius:6px;display:block">` : ""}</td>
        <td style="white-space:nowrap">${fmt(c.t_onset, 2)} 秒</td><td class="r"><b>${c.too_fast ? "？" : c.rough_kmh != null ? fmt(c.rough_kmh, 0) : "—"}</b></td><td>${st}</td>
        <td>${c.status === "ok" ? `<button class="btn sm ${this.editing === c.id ? "primary" : ""}">確認する</button>` : ""}</td></tr>`);
      $("input", tr).onchange = async (e) => { await api.post("/api/batch/update", { id: c.id, selected: e.target.checked }); c.selected = e.target.checked; count(); };
      const btn = $("button", tr);
      if (btn) btn.onclick = () => { this.editing = c.id; go("fastest"); };
      tb.appendChild(tr);
    }
    const run = (all) => Task.start("batch_analyze", { all }, (okk) => { toast(okk ? "詳しい解析が終わりました" : "一部の候補を解析できませんでした", okk ? "ok" : "bad"); Task.finished(true, "fastest"); }, "選んだ候補を詳しく解析しています");
    $("#run", card).onclick = () => run(false);
    $("#again", card).onclick = () => run(true);
    stackOnPhone($("table", card));
    el.appendChild(card);
  },

  // ---- ② 打つ人・着地点の確認
  async openEditor(id) {
    const c = this.cands.find((x) => x.id === id);
    if (!c) return;
    const host = this.editorHost;
    host.innerHTML = "";
    this.moved = false;
    const pt = { hitter: c.hitter ? { ...c.hitter } : null, landing: c.landing ? { ...c.landing } : null };
    let tool = "hitter";
    const ov = (await api.get("/api/calib/overlay")).overlay;
    const card = h(`<div class="card"><div class="row" style="margin-bottom:8px"><h2 style="margin:0;flex:1">② ${fmt(c.t_onset, 2)} 秒の候補の「打つ人の足元」と「着地点」</h2>
      <button class="btn sm ghost" id="close">閉じる</button></div>
      <div class="workspace"><div class="left"></div><div class="side stack"></div></div></div>`);
    host.appendChild(card);
    const left = $(".left", card), side = $(".side", card);
    const proj = {};
    const fv = new FrameView(left, {
      width: 1920, loupe: true,
      draw: (ctx, f) => {
        drawCourtOverlay(ctx, f, ov, 0.5);
        if (proj.hitter && proj.landing) drawPolyline(ctx, f, [proj.hitter, proj.landing], "#60a5fa", 3, [10, 6]);
        if (proj.hitter) drawMarker(ctx, f, ...proj.hitter, "#f97316", "打つ人の足元", "dot");
        if (proj.landing) drawMarker(ctx, f, ...proj.landing, "#ef4444", "着地点", "dot");
      },
      onClick: async (u, v) => {
        const r = await api.post("/api/floor", { u, v });
        if (!r.ok) return toast(r.error, "bad");
        pt[tool] = { x: +r.x.toFixed(3), y: +r.y.toFixed(3) };
        this.moved = true;
        if (tool === "hitter") { tool = "landing"; fv.setTip("シャトルが落ちた所（床）をクリック。画面の外なら、そのままで決定"); }
        await upd();
      },
    });
    const tl = new Timeline(left, { onSeek: (t, i) => fv.show(i), range: () => [c.start_s, c.end_s], keys: false });
    side.appendChild(h(`<div class="callout">推定した位置が入っています。<b>オレンジ</b>が打つ人の足元、<b>赤</b>が着地点です。違っていれば、ボタンで選んでから動画の<b>床の上</b>をクリックしてください。動画は下の時間軸で前後に動かせます。</div>`));
    const ctl = h(`<div class="card" style="padding:12px"><div class="stack">
      <button class="btn block" data-t="hitter"></button><button class="btn block" data-t="landing"></button></div>
      <div id="dia" style="margin-top:10px"></div>
      <div class="row" style="margin-top:12px"><button class="btn primary" id="ok" style="flex:1">この位置で決定</button></div>
      <p class="muted small" style="margin:6px 0 0">決定すると「詳しく解析する」にも印がつきます。</p></div>`);
    side.appendChild(ctl);
    const refreshBtns = () => {
      const lab = { hitter: "① 打つ人の足元", landing: "② シャトルの着地点" };
      for (const b of $$("[data-t]", ctl)) {
        const k = b.dataset.t, p = pt[k];
        b.className = "btn block" + (tool === k ? " primary" : "");
        b.innerHTML = `${lab[k]}　${p ? `<span class="badge ${tool === k ? "" : "ok"}">x ${fmt(p.x, 2)} / y ${fmt(p.y, 2)} m</span>` : '<span class="badge warn">未設定</span>'}`;
        b.onclick = () => { tool = k; refreshBtns(); fv.setTip(k === "hitter" ? "打つ人の足元（床）をクリック" : "シャトルが落ちた所（床）をクリック"); };
      }
      $("#dia", ctl).innerHTML = Court.svg(App.landmarks, {
        theta: (App.calib && App.calib.view && App.calib.view.theta) || 0, camera: true,
        points: [pt.hitter && { ...pt.hitter, color: "#f97316", label: "打つ人" }, pt.landing && { ...pt.landing, color: "#ef4444", label: "着地" }].filter(Boolean),
        line: pt.hitter && pt.landing ? [[pt.hitter.x, pt.hitter.y], [pt.landing.x, pt.landing.y]] : null,
      });
    };
    const upd = async () => {
      const pts = [pt.hitter, pt.landing].map((p) => p ? [p.x, p.y, 0] : [0, 0, 0]);
      const r = await api.post("/api/project", { points: pts });
      proj.hitter = pt.hitter ? r.points[0] : null; proj.landing = pt.landing ? r.points[1] : null;
      refreshBtns(); fv.redraw();
    };
    $("#close", card).onclick = () => { this.editing = null; go("fastest"); };
    $("#ok", ctl).onclick = async () => {
      if (!pt.hitter || !pt.landing) return toast("2 か所とも決めてください", "bad");
      await api.post("/api/batch/update", { id: c.id, hitter: pt.hitter, landing: pt.landing, confirmed: true, selected: true });
      toast(`${fmt(c.t_onset, 2)} 秒の候補を確認しました`, "ok");
      // 次の「選んだ・未確認」の候補へ（速い順）
      const next = this.cands.filter((x) => x.id !== c.id && x.selected && !x.confirmed && x.status === "ok").sort((a, b) => (b.rough_kmh ?? 0) - (a.rough_kmh ?? 0))[0];
      this.editing = next ? next.id : null;
      go("fastest");
    };
    fv.setTip("打つ人の足元（床）をクリック");
    await upd();
    // 打った少し後のコマ（打つ人の足元とシャトルの両方が見える）
    tl.seek(Math.min(c.end_s, (c.t_impact ?? c.t_onset) + 0.05));
    host.scrollIntoView({ behavior: "smooth", block: "start" });
  },
};
