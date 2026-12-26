// 基礎打ちの解析（動画を選ぶ → 練習の種類を選ぶ → 解析する → まとめと続いた打ち合いの表。ROADMAP v2 の G6）
// コート合わせはいらない。前の解析が残っていれば、それをすぐ開く
"use strict";

const LONG = 10;   // 「長く続いた」とみなす本数（drill.LONG_STREAK）

App.views.drill = {
  title: "基礎打ちの解析",
  crumb: () => App.meta ? App.meta.name : "",
  sel: null,   // 選んでいる打ち合い（drill_segments.csv の行）

  async render(el) {
    if (!requireVideo(el)) return;
    const r = await api.get("/api/drill");
    if (!r.ok) { el.appendChild(h(`<div class="card"><p>${esc(r.error)}</p></div>`)); }
    this.renderStart(el, r);
    if (!r.ok || !r.done) return;
    this.renderSummary(el, r);
    this.renderTable(el, r);
    this.renderExport(el, r);
  },

  leave() { this.unbindKeys(); },
  unbindKeys() { if (this.keyh) { window.removeEventListener("keydown", this.keyh); this.keyh = null; } },

  // ---- 練習の種類を選んで解析する
  renderStart(el, r) {
    const kind = r.kind || "";
    const when = r.done && r.analysed_at ? new Date(r.analysed_at * 1000).toLocaleString("ja-JP") : "";
    const card = h(`<div class="card"><h2>${r.done ? "練習の種類と解析" : "基礎打ちを解析する"}</h2>
      <p class="desc">${r.done
        ? `${esc(when)} に解析した結果を開いています。練習の種類を変えると、まとめだけをすぐ作り直します（もう一度解析はしません）。${r.recounted
          ? "</p><p class=\"callout\">続いた打ち合いの数え方が新しくなったので、前の練習の分も合わせて、今の数え方でまとめ直しました。前に見た回数や本数と違うことがあります。" : ""}`
        : "2 人で続けて打ち合う練習の動画から、打った数・打つ間隔（テンポ）・何本続いたかを数えます。コート合わせはいりません。"}</p>
      <div class="field"><label>練習の種類</label>
        <div class="seg" id="kinds" style="flex-wrap:wrap">${(r.kinds || []).map((k) =>
          `<button data-v="${esc(k.id)}" class="${k.id === kind ? "on" : ""}">${esc(k.label)}</button>`).join("")}</div></div>
      <label class="row small" style="gap:6px;margin-top:10px"><input type="checkbox" id="people" checked>
        どちらが打ったかも分ける（人を探すので、時間が少し長くかかります）</label>
      ${modelChoice(r)}
      <div class="row" style="margin-top:12px;gap:8px;flex-wrap:wrap">
        <button class="btn ${r.done ? "" : "primary"}" id="run">${r.done ? "解析し直す" : "解析する"}</button>
        <span class="muted small" id="eta"></span>
        <span class="muted small" id="kmsg">${kind ? "" : "練習の種類を選んでください（あとから変えられます）。"}</span></div></div>`);
    el.appendChild(card);
    const useModel = bindModelChoice(card, (on) => {
      const m = on ? r.minutes_model : r.minutes, plain = r.minutes && minutesText(r.minutes);
      $("#eta", card).textContent = m ? `目安 ${minutesText(m)}${on && plain && r.minutes < m && plain !== minutesText(m) ? `（ふつうの見つけ方なら ${plain}）` : ""}。解析中もほかの画面は使えます。` : "";
    });
    let chosen = kind;
    $$("#kinds button", card).forEach((b) => {
      b.onclick = async () => {
        chosen = b.dataset.v;
        $$("#kinds button", card).forEach((x) => x.classList.toggle("on", x === b));
        $("#kmsg", card).textContent = "";
        if (!r.done) return;
        const q = await api.post("/api/drill/kind", { kind: chosen });
        if (!q.ok) return toast(q.error, "bad");
        toast("練習の種類を変えて、まとめを作り直しました", "ok");
        go("drill");
      };
    });
    $("#run", card).onclick = () => Task.start("drill", { kind: chosen || null, people: $("#people", card).checked, model: useModel() }, (okk) => {
      toast(okk ? "基礎打ちの解析が終わりました" : "解析できませんでした（理由は画面の下に出ています）", okk ? "ok" : "bad");
      Task.finished(okk, "drill");
    }, "基礎打ちの解析");
  },

  /** 打った側の名前（分け方が左右か、手前と奥か）。 */
  sideNames(r) {
    return r.sides && r.sides.split === "left_right" ? { h: "左の人", o: "右の人" } : { h: "手前の人", o: "奥の人" };
  },

  /** 打った側を入れかえる（i があればその打ち合いだけ）。もう一度押すと元に戻る。解析し直しても残る。 */
  async swapSides(i = null) {
    const q = await api.post("/api/drill/swap_sides", i == null ? {} : { i });
    if (!q.ok) return toast(q.error, "bad");
    toast("打った人を入れかえて、まとめを作り直しました。解析し直しても、このままです。", "ok");
    const y = $("#content").scrollTop;
    await go("drill");
    $("#content").scrollTop = y;
  },

  // ---- まとめのカード（G5）
  renderSummary(el, r) {
    const warn = warnBox((r.warnings || []).filter((w) => !(App.meta.warnings || []).includes(w)));
    if (warn) el.appendChild(warn);
    const st = r.stats || {}, tp = st.tempo || {}, sh = st.streak_hits || {}, bs = st.tempo_by_side || {};
    const kindLabel = ((r.kinds || []).find((k) => k.id === st.kind) || {}).label || "決めていない";
    const sideName = this.sideNames(r);
    const sided = (r.segments || []).some((s) => s.n_h + s.n_o);
    const kpi = (l, v, unit, s, main = false) => `<div class="kpi ${main ? "main" : ""}"><div class="l">${l}</div>
      <div class="v">${v}<small>${unit}</small></div><div class="s">${s}</div></div>`;
    const rough = st.rough_share ? "（目安）" : "";     // 打つ所が写っていない動画（drill_sure）
    const ends = Object.entries(st.ends || {}).sort((a, b) => b[1].n - a[1].n).map(([k, v]) => `${esc(k)} ${v.n} 回`).join("・");
    const sides = ["h", "o"].filter((k) => bs[k] && bs[k].median_s != null)
      .map((k) => `${sideName[k]}が打った後 ${fmt(bs[k].median_s, 2)} 秒`).join("・");
    const card = h(`<div class="card"><div class="row" style="margin-bottom:8px;flex-wrap:wrap;gap:8px">
        <h2 style="margin:0;flex:1">まとめ（${esc(kindLabel)}）</h2>
        <button class="btn sm" id="report">レポートを開く</button></div>
      <div class="kpis">
        ${kpi("打つ間隔（テンポ）", fmt(tp.alternating ? tp.mean_s : tp.median_s, 2), "秒",
          tp.alternating ? "短い間と長い間が交互なので平均" : `まん中の値。平均 ${fmt(tp.mean_s, 2)} 秒`, true)}
        ${kpi("打った数", st.n_hits ?? "—", "本", `1 分あたり ${fmt(st.hits_per_min, 1)} 本`)}
        ${kpi(`続いた打ち合い${rough}`, st.n_streaks ?? "—", "回", `まん中 ${sh.median ?? "—"} 本・最長 ${sh.max ?? "—"} 本`)}
        ${kpi("打ち合っていた時間", fmt((st.active_share || 0) * 100, 0), "%", `${fmt((st.active_s || 0) / 60, 1)} 分 / ${fmt((st.duration_s || 0) / 60, 1)} 分`)}
      </div>
      ${st.rough_words ? `<div class="callout" id="rough" style="margin-top:12px">${esc(st.rough_words)}</div>` : ""}
      <ul class="small" style="margin:12px 0 0;padding-left:18px">
        <li>${LONG} 本以上続いた打ち合い${rough}：${fmt((sh.share_10_plus || 0) * 100, 0)}%</li>
        ${sides ? `<li>${sides}</li>` : ""}
        ${sided ? `<li>打った数：${["h", "o"].map((k) => `${sideName[k]} ${r.segments.reduce((a, s) => a + s["n_" + k], 0)} 本`).join("・")}（続いた打ち合いの中）</li>` : ""}
        ${ends ? `<li>終わり方：${ends}</li>` : ""}
        ${(st.trend_words || []).map((w) => `<li>${/なった|増えた|減った/.test(w) ? `<b>${esc(w)}</b>` : esc(w)}</li>`).join("")}
      </ul>
      <p class="muted small" style="margin:8px 0 0">数字は動画から自動で数えた<b>目安</b>です。打った瞬間を見落とすと、打ち合いが途中で切れて短く出ます。</p>
      ${sided ? `<div class="row" style="margin-top:10px;gap:8px;flex-wrap:wrap"><button class="btn sm" id="swap">${sideName.h}と${sideName.o}を入れかえる</button>
        <span class="muted small" style="flex:1;min-width:200px">${r.sides.swap_all ? "<b>入れかえてあります</b>（もう一度押すと元に戻ります）。" : "どちらが打ったかが全部逆のときに押します。"}
        1 回の打ち合いだけ逆のときは、下の表の行を押して、その場面の中で直せます。</span></div>` : ""}</div>`);
    el.appendChild(card);
    if (!sided && (r.segments || []).length) {
      const b = card.appendChild(h(`<div class="row" style="margin-top:10px;gap:8px;flex-wrap:wrap"><button class="btn sm">どちらが打ったかを分ける</button>
        <span class="muted small" style="flex:1;min-width:200px">2 人の数を分けて数えます。人だけを探すので、はじめから解析し直すより早く終わります。</span></div>`));
      $("button", b).onclick = () => Task.start("drill", { kind: r.kind || null, sides_only: true }, (okk) => {
        toast(okk ? "どちらが打ったかを分けました" : "分けられませんでした（理由は画面の下に出ています）", okk ? "ok" : "bad");
        Task.finished(okk, "drill");
      }, "どちらが打ったかを分ける");
    }
    if (sided) $("#swap", card).onclick = () => this.swapSides();
    this.renderPrevious(card);
    $("#report", card).onclick = () => window.open(`/report/drill?t=${Date.now()}`, "_blank");
  },

  /** 同じ種類の前の練習と比べる。良くなった・悪くなったは決めつけず、数字の動きだけを出す（速いテンポがよいかは練習しだい）。 */
  async renderPrevious(card) {
    const r = await api.get("/api/drill/previous");
    const p = r.ok && r.previous, n = r.now;
    if (!card.isConnected) return;
    if (!p) return this.renderApart(card, r);
    const rows = [["打つ間隔（テンポ）", "tempo_s", 2, "秒", 1, "短くなった", "長くなった"], ["続いた本数（まん中）", "streak_median", 0, "本", 1, "減った", "増えた"],
      ["いちばん長く続いた本数", "streak_max", 0, "本", 1, "減った", "増えた"], [`${LONG} 本以上続いた割合`, "share_10_plus", 0, "%", 100, "減った", "増えた"]]
      .filter(([, k]) => p[k] != null && n[k] != null)
      .map(([l, k, d, unit, m, less, more]) => {
        const a = +(p[k] * m).toFixed(d), b = +(n[k] * m).toFixed(d);
        const mark = (x) => k !== "tempo_s" && x.rough ? "（目安）" : "";
        if (k !== "tempo_s" && (p.rough || n.rough))
          return `<tr><td>${l}</td><td class="r" data-l="前の回">${fmt(a, d)} ${unit}${mark(p)}</td><td class="r" data-l="今回"><b>${fmt(b, d)} ${unit}</b>${mark(n)}</td><td data-l="違い" class="muted">—</td></tr>`;
        return `<tr><td>${l}</td><td class="r" data-l="前の回">${fmt(a, d)} ${unit}</td><td class="r" data-l="今回"><b>${fmt(b, d)} ${unit}</b></td><td data-l="違い">${a === b ? "同じ" : `${fmt(Math.abs(b - a), d)} ${unit === "%" ? "ポイント" : unit}${b < a ? less : more}`}</td></tr>`;
      });
    if (!rows.length) return;
    const when = p.date === n.date ? "同じ日" : p.date.replace(/-0?/g, "/");
    card.appendChild(h(`<div id="prev" style="margin-top:14px;padding-top:12px;border-top:1px solid var(--line)"><h3 style="margin:0 0 6px">前の同じ練習と比べる（${esc(when)}の ${esc(p.video)}）</h3>
      <div style="overflow:auto"><table class="tbl"><thead><tr><th></th><th class="r">前の回</th><th class="r">今回</th><th>違い</th></tr></thead><tbody>${rows.join("")}</tbody></table></div>
      ${p.rough || n.rough ? `<p class="small" style="margin:6px 0 0">${p.rough && n.rough ? "どちらの回も" : p.rough ? "前の回は" : "今回は"}、打つ所が画面に写っていない打球が多いので、続いた本数は目安です。増えた・減ったとは言えません。</p>` : ""}
      <p class="muted small" style="margin:6px 0 0">撮る場所や明るさが違うと、数え方も少し変わります。1 回の違いより、何回かの動きを見てください。${r.n_before > 1 ? ` <a href="#" onclick="go('history');return false">全部の回の記録を見る</a>` : ""}</p></div>`));
  },

  /** 同じ種類の前の練習はあるのに、見つけ方が違うので比べられないとき：理由と、解析し直す道を出す。 */
  renderApart(card, r) {
    const apart = r.apart || [], n = r.now;
    if (!apart.length) return;
    const old = apart.some((x) => x.hits_version !== n.hits_version), other = apart.some((x) => x.detector !== n.detector);
    const why = [old ? "打球の数え方が、アプリを新しくする前と後で違う" : "", other ? "シャトルの見つけ方が違う" : ""].filter(Boolean).join("・");
    const box = card.appendChild(h(`<div class="callout" id="apart" style="margin-top:14px">同じ種類の前の練習が ${apart.length} 回ありますが、<b>このままでは比べられません</b>（${why}）。
      同じ見つけ方で解析し直すと、ここに前の練習との違いが出ます。
      <div class="row" style="margin-top:8px"><button class="btn sm">解析し直す動画を選ぶ</button></div></div>`));
    $("button", box).onclick = () => go("queue", { again: [n.video, ...apart.map((x) => x.video)] });
  },

  // ---- 見どころの動画と、表の CSV
  renderExport(el, r) {
    const segs = r.segments || [];
    if (!segs.length) return;
    const names = this.sideNames(r), sided = segs.some((s) => s.n_h + s.n_o);
    const card = h(`<div class="card"><h2>動画と表にして保存する</h2>
      <p class="desc">見どころは、長く続いた打ち合いを、シャトルの通り道・打った印・続いた本数を重ねた動画にし、つないだ 1 本も作ります（1 回 1 分まで。4K で 3 回 2〜3 分）。</p>
      <div class="row" style="gap:8px;flex-wrap:wrap"><span class="small">長く続いた打ち合いの上位</span>
        <select class="input" id="hln" style="width:auto"><option>1</option><option selected>3</option><option>5</option><option>10</option></select><span class="small">回</span>
        <button class="btn" id="hlgo">見どころの動画を作る</button>${r.highlights ? '<button class="btn sm" id="hlopen">見どころを開く</button>' : ""}</div>
      <div class="row" style="gap:8px;margin-top:10px;flex-wrap:wrap"><button class="btn sm" id="csv">打ち合いの表を保存（Excel で開けます）</button></div></div>`);
    el.appendChild(card);
    $("#hlgo", card).onclick = () => Task.start("drill_highlights", { n: +$("#hln", card).value }, (okk) => {
      toast(okk ? "見どころの動画を作りました" : "作れませんでした（理由は画面の下に出ています）", okk ? "ok" : "bad");
      Task.finished(okk, "drill", "drill", "#hlopen");
    }, "基礎打ちの見どころを書き出しています");
    if (r.highlights) $("#hlopen", card).onclick = () => openPath(r.highlights);
    $("#csv", card).onclick = () => saveCsv(`${App.meta.name.replace(/\.[^.]+$/, "")}_打ち合い.csv`, [
      ["始まり（秒）", "終わり（秒）", "長さ（秒）", "本数", ...(sided ? [`${names.h}の本数`, `${names.o}の本数`] : []), "終わり方"],
      ...segs.map((s) => [fmt(s.t_start, 2), fmt(s.t_end, 2), fmt(s.t_end - s.t_start, 2), s.n_hits, ...(sided ? [s.n_h, s.n_o] : []), s.end || "分からない"])]);
  },

  // ---- 続いた打ち合いの表（G4）。行を押すとその場面へ
  renderTable(el, r) {
    const segs = r.segments || [];
    const names = this.sideNames(r), sideHead = `${names.h} / ${names.o}`;
    this.names = names;
    const st = r.stats || {}, notes = [];   // まとめと表で数が違って見えるときだけ、理由を書く
    if (st.n_streaks_joined) notes.push(`打った瞬間の見落としで切れたとみられる ${st.n_streaks_joined} か所をつなぐ（回数が違います）`);
    if (segs.length && st.streak_hits && st.streak_hits.max !== Math.max(...segs.map((s) => s.n_hits)))
      notes.push("間隔が短すぎる・長すぎる所を、見つけすぎ・見落としとみて数え直す（最長の本数などが違います）");
    const sided = segs.some((s) => s.n_h + s.n_o);
    // 1 本だけのもの（球を返した・打ち出しただけなど）は続いた打ち合いを探すじゃまになるので、はじめは隠す。全部が 1 本なら出す
    const nOne = segs.filter((s) => s.n_hits === 1).length, fold = nOne > 0 && nOne < segs.length;
    const apart = fold && st.n_single != null;     // まとめが、1 本だけのものを回数に入れていない（前の版の結果は入れている）
    const card = h(`<div class="card"><h2>続いた打ち合い（${apart ? `${segs.length - nOne} 回・ほかに 1 本だけ ${nOne} 回` : `${segs.length} 回${nOne ? `・うち 1 本だけ ${nOne} 回` : ""}`}）</h2>
      <p class="desc">行を押すと、その打ち合いの場面を下に出します。「本数」の多い順にも並べられます。${sided ? `「打った側」は ${esc(sideHead)} の本数です。` : ""}</p>
      ${notes.length ? `<p class="desc">この表は見つけたままの数です。上のまとめは、次のように直してから数えます：${notes.join("、")}。</p>` : ""}
      <div class="seg" id="sort" style="margin-bottom:8px"><button data-v="time">時刻の順</button><button data-v="n">本数の多い順</button></div>
      ${fold ? `<label class="row small" style="gap:6px;margin-bottom:8px"><input type="checkbox" id="ones" ${this.ones ? "checked" : ""}> 1 本だけのものも出す</label>` : ""}
      <div style="overflow:auto;max-height:60vh"><table class="tbl drill-tbl"><thead><tr><th>始まり</th><th class="r">本数</th>
        <th class="r">長さ</th>${sided ? `<th class="r" title="${esc(sideHead)}">打った側</th>` : ""}<th>終わり方</th></tr></thead><tbody></tbody></table></div>
      <div id="detail"></div></div>`);
    el.appendChild(card);
    const sort = this.sort || "time";
    $$("#sort button", card).forEach((b) => {
      b.classList.toggle("on", b.dataset.v === sort);
      b.onclick = () => { this.sort = b.dataset.v; go("drill"); };
    });
    if (fold) $("#ones", card).onchange = (e) => { this.ones = e.target.checked; go("drill"); };
    const rows = segs.map((s, i) => ({ ...s, i })).filter((s) => !fold || this.ones || s.n_hits > 1 || s.i === this.sel);
    if (sort === "n") rows.sort((a, b) => b.n_hits - a.n_hits);
    const tb = $("tbody", card);
    for (const s of rows) {
      const tr = h(`<tr class="click" data-i="${s.i}"><td>${this.mmss(s.t_start)}</td><td class="r"><b>${s.n_hits}</b></td>
        <td class="r">${fmt(s.t_end - s.t_start, 1)} 秒</td>${sided ? `<td class="r">${s.n_h + s.n_o ? `${s.n_h} / ${s.n_o}` : "—"}</td>` : ""}
        <td>${esc(s.end || "分からない")}</td></tr>`);
      tr.onclick = () => this.select(card, s.i, true);
      tb.appendChild(tr);
    }
    if (this.sel != null && this.sel < segs.length) this.select(card, this.sel, false);
  },

  mmss(t) { return `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`; },

  async select(card, i, scroll) {
    this.sel = i;
    $$("tbody tr", card).forEach((tr) => tr.classList.toggle("sel", +tr.dataset.i === i));
    const v = await api.get(`/api/drill_scene?i=${i}`);
    if (!v.ok || this.sel !== i) { if (!v.ok) toast(v.error, "bad"); return; }
    const host = $("#detail", card);
    host.innerHTML = "";
    this.unbindKeys();
    const box = h(`<div style="margin-top:14px;padding-top:12px;border-top:1px solid var(--line)">
      <div class="row" style="margin-bottom:6px;gap:8px;flex-wrap:wrap"><h3 style="margin:0;flex:1 0 auto">${this.mmss(v.t_start)} から ${v.n_hits} 本${v.n_hits > 1 ? "続いた打ち合い" : ""}</h3>
        <div class="row" style="gap:8px;flex-wrap:nowrap"><button class="btn sm" id="prevseg">◀ 前の打ち合い</button><button class="btn sm" id="nextseg">次の打ち合い ▶</button></div></div>
      <p class="desc"><span style="color:#ea580c">●</span> が見つけたシャトル、<span style="color:#ea580c">線</span> は少し前からの通り道です。
        「▶ 再生」（キーボードのスペース）で、打ち合いの少し前から終わりまでを繰り返し見られます。止めている間は ← → でコマを送れます。</p>
      <div id="scene" style="position:relative"></div><div id="step"></div></div>`);
    host.appendChild(box);
    // 表に戻らずに、表の並びのまま続けて見る
    const order = $$("tbody tr", card).map((tr) => +tr.dataset.i), at = order.indexOf(i);
    for (const [id, k] of [["#prevseg", at - 1], ["#nextseg", at + 1]]) {
      const b = $(id, box);
      b.disabled = order[k] == null;
      b.onclick = () => this.select(card, order[k], true);
    }
    if (v.frames.length && v.image_size) this.renderScene(box, v);
    if (v.hits.some((x) => x[1])) {
      const fix = h(`<div class="row" style="margin-top:8px;gap:8px;flex-wrap:wrap"><button class="btn sm" id="swap1">この打ち合いの打った人を入れかえる</button>
        <span class="muted small" style="flex:1;min-width:200px">「〇 本目」の後に出る人が、実際に打った人と逆のときに押します。</span></div>`);
      $("#swap1", fix).onclick = () => this.swapSides(i);
      box.appendChild(fix);
    }
    if (scroll) box.scrollIntoView({ behavior: "smooth", block: "start" });
  },

  // 場面：コマの画像に、元の画像の大きさの座標で SVG を重ねる（ショットの一覧の場面と同じ見せ方）
  renderScene(box, v) {
    const [W, H] = v.image_size, frames = v.frames;
    let k = 0, playing = 0;
    const scene = $("#scene", box), step = $("#step", box);
    scene.innerHTML = `<img style="width:100%;display:block;border-radius:6px;background:#0f172a;aspect-ratio:${W}/${H}">
      <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" style="position:absolute;inset:0;width:100%;height:100%">
        <polyline id="trail" fill="none" stroke="#ea580c" stroke-width="${W / 400}" opacity=".8"/>
        <circle id="now" r="${W / 180}" fill="#ea580c" stroke="#fff" stroke-width="${W / 700}" class="hidden"/></svg>`;
    step.innerHTML = `<div class="row" style="gap:8px;margin-top:8px;flex-wrap:wrap">
        <button class="btn sm" id="prev">◀ 前のコマ</button><button class="btn sm" id="next">次のコマ ▶</button>
        <button class="btn sm primary" id="play">▶ 再生</button>
        <select id="speed" title="再生の速さ"><option value="1">ふつうの速さ</option><option value="0.5">1/2 の速さ</option>
          <option value="0.25">1/4 の速さ</option></select>
        <input type="range" id="sl" min="0" max="${frames.length - 1}" value="0" style="flex:1;min-width:120px">
        <span class="small muted" id="when" style="min-width:150px"></span></div>
      <div class="row" style="gap:8px;margin-top:8px;flex-wrap:wrap">
        <button class="btn sm" id="hprev">◀ 前の打球</button><button class="btn sm" id="hnext">次の打球 ▶</button>
        <button class="btn sm" id="hadd">この瞬間に打っている（数え忘れ）</button>
        <button class="btn sm" id="hdel">この球は打っていない</button>
        <span class="muted small" style="flex:1;min-width:200px">数えまちがいは、シャトルに当たった瞬間のコマで止めて直します。まとめもすぐ直り、逆のボタンで元に戻ります。</span></div>`;
    const img = $("img", scene), sl = $("#sl", step), now = $("#now", scene), trail = $("#trail", scene);
    const hitT = v.hits.map((x) => x[0]);
    const NEAR = 0.15;                                   // 同じ打球とみなす時刻の差（drill_user.SAME_HIT_S）
    const hitAt = (t) => hitT.find((x) => Math.abs(x - t) <= NEAR);
    const show = (i) => {
      k = Math.min(frames.length - 1, Math.max(0, i));
      const [f, t, x, y] = frames[k];
      img.src = frameUrl(f, 1280);
      sl.value = k;
      now.classList.toggle("hidden", x == null);
      if (x != null) { now.setAttribute("cx", x); now.setAttribute("cy", y); }
      // 通り道：このコマまでの 0.5 秒
      trail.setAttribute("points", frames.slice(0, k + 1).filter((q) => q[2] != null && q[1] >= t - 0.5).map((q) => `${q[2]},${q[3]}`).join(" "));
      const n = hitT.filter((ht) => ht <= t + 1e-3).length;
      const who = n && v.hits[n - 1][1] ? `（${this.names[v.hits[n - 1][1]]}）` : "";
      $("#when", step).textContent = `${fmt(t, 2)} 秒・${n ? `${n} 本目${who}` : "打つ前"}${x == null ? "・シャトルは見つからず" : ""}`;
      const on = hitAt(t) != null;
      $("#hadd", step).disabled = on; $("#hdel", step).disabled = !on;
      $("#hprev", step).disabled = !hitT.some((x) => x < t - 0.05);
      $("#hnext", step).disabled = !hitT.some((x) => x > t + 0.05);
      now.setAttribute("r", W / (on ? 90 : 180));        // 打った瞬間は印を大きく
      $("#prev", step).disabled = k === 0;
      $("#next", step).disabled = k === frames.length - 1;
    };
    const speedSel = $("#speed", step), playBtn = $("#play", step);
    try { speedSel.value = localStorage.getItem("drill.playSpeed") || "1"; } catch { /* 保存できなくても動く */ }
    speedSel.onchange = () => { try { localStorage.setItem("drill.playSpeed", speedSel.value); } catch { /* 同上 */ } };
    const loaded = () => (img.complete ? Promise.resolve() : new Promise((r) => { img.onload = img.onerror = () => r(); }));
    const stop = () => { playing++; playBtn.textContent = "▶ 再生"; };
    const play = async () => {
      const id = ++playing;
      playBtn.textContent = "■ 止める";
      if (k >= frames.length - 1) k = 0;
      while (id === playing && box.isConnected) {
        const t0 = performance.now(), ta = frames[k][1];
        show(k);
        await loaded();
        if (id !== playing || !box.isConnected) return;
        const end = k >= frames.length - 1, nk = end ? 0 : k + 1;
        const wait = end ? 700 : (frames[nk][1] - ta) * 1000 / +speedSel.value;
        await new Promise((r) => setTimeout(r, Math.max(0, wait - (performance.now() - t0))));
        if (id !== playing) return;
        k = nk;
      }
    };
    playBtn.onclick = () => { playBtn.blur(); if (playBtn.textContent.startsWith("■")) stop(); else play(); };
    $("#prev", step).onclick = () => { stop(); show(k - 1); };
    $("#next", step).onclick = () => { stop(); show(k + 1); };
    sl.oninput = () => { stop(); show(+sl.value); };
    const nearest = (t) => frames.reduce((a, q, j) => (Math.abs(q[1] - t) < Math.abs(frames[a][1] - t) ? j : a), 0);
    $("#hprev", step).onclick = () => { stop(); show(nearest(hitT.filter((x) => x < frames[k][1] - 0.05).pop())); };
    $("#hnext", step).onclick = () => { stop(); show(nearest(hitT.find((x) => x > frames[k][1] + 0.05))); };
    const edit = async (hit) => {
      stop();
      const t = frames[k][1];
      const q = await api.post("/api/drill/edit_hit", { t, hit });
      if (!q.ok) return toast(q.error, "bad");
      toast(hit ? "数えました。まとめも直しました" : "数えるのをやめました。まとめも直しました", "ok");
      this.sel = q.i; this.at = t;                       // 同じコマに戻って続ける
      const y = $("#content").scrollTop;
      await go("drill");
      $("#content").scrollTop = y;
    };
    $("#hadd", step).onclick = () => edit(true);
    $("#hdel", step).onclick = () => edit(false);
    this.keyh = (e) => {
      if (!box.isConnected || ["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName) || e.ctrlKey || e.altKey || e.metaKey) return;
      if (e.key === "ArrowLeft") { stop(); show(k - 1); e.preventDefault(); }
      if (e.key === "ArrowRight") { stop(); show(k + 1); e.preventDefault(); }
      if (e.key === " ") { playBtn.click(); e.preventDefault(); }
    };
    window.addEventListener("keydown", this.keyh);
    show(this.at == null ? 0 : nearest(this.at));
    this.at = null;
  },
};
