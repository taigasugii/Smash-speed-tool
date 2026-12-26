// まとめて解析：動画のフォルダの、まだ解析していない動画を順に解析する（ROADMAP v2 の L3）
"use strict";

App.views.queue = {
  title: "まとめて解析",
  /** opts.again：解析し直したい動画の名前（基礎打ちの画面の「解析し直す動画を選ぶ」から）。 */
  async render(el, opts = {}) {
    const r = await api.get("/api/queue");
    const want = opts.again || [];
    const top = h(`<div class="card"><h2>新しい動画を、まとめて順に解析します</h2>
      <p class="desc">動画のフォルダの中で、まだ解析していない動画を選んで「選んだ動画を順に解析する」を押すと、1 本ずつ続けて解析します（かかる時間の目安は、選ぶとボタンの横に出ます）。
        基礎打ちの解析（打った数・時刻。コート合わせはいりません）と、その動画のコート合わせを保存してあればショットの一覧も作ります。
        止めるときは画面の下の「中止」。続きは、残りの動画を選んでもう一度押します。押したときだけ動きます。</p>
      <div id="dir"></div>
      <div class="row" style="flex-wrap:wrap;gap:12px;margin-top:8px">
        <button class="btn sm" id="reload">一覧を新しくする</button>
        <label class="row small"><input type="checkbox" id="people" checked> 基礎打ちで、どちらが打ったかも分ける（時間が少し長くかかります）</label>
        ${modelChoice(r)}
        <label class="row small"><input type="checkbox" id="awake"> 解析が終わるまで、PC を自動でスリープさせない（画面は消えます。電源につないでおいてください）</label>
      </div></div>`);
    el.appendChild(top);
    $("#dir", top).appendChild(pathField("解析する動画のフォルダ", "videos_dir", "dir", { onPick: () => go("queue") }));
    $("#dir input", top).value = r.videos_dir || "";
    $("#awake", top).checked = !!App.state.keep_awake;
    $("#awake", top).onchange = (e) => App.save({ keep_awake: e.target.checked });
    $("#reload", top).onclick = () => go("queue");
    const items = (r.items || []).slice().sort((a, b) => b.mtime - a.mtime);     // 撮ったばかりの動画を上に。解析もこの順
    const nTodo = items.filter((x) => !x.done).length;
    const c = h(`<div class="card"><div class="row" style="margin-bottom:10px">
        <h2 style="margin:0;flex:1">動画（${items.length} 本・まだのもの ${nTodo} 本）</h2>
        <label class="row small" title="前と同じ動画を、今の見つけ方で解析し直します"><input type="checkbox" id="again" ${want.length ? "checked" : ""}> 済んだ基礎打ちも選ぶ（解析し直す）</label>
        <button class="btn sm ghost" id="all">まだのものを全部選ぶ</button>
        <span class="muted small" id="eta"></span><button class="btn primary" id="go" disabled>選んだ動画を順に解析する</button></div>
      <div class="callout hidden" id="note" style="margin-bottom:10px"></div>
      <div style="overflow:auto"><table class="tbl stack-sm"><thead><tr><th></th><th>動画</th><th class="r">大きさ</th><th>日時</th>
        <th>基礎打ちの解析</th><th>コート合わせ</th><th>ショットの一覧</th><th></th></tr></thead><tbody></tbody></table></div>
      <p class="muted small" style="margin-top:8px">${r.error ? esc(r.error) : "解析した結果は「設定」の保存先（" + esc(r.out_root || "") + "）に入ります。"}</p></div>`);
    el.appendChild(c);
    const tb = $("tbody", c);
    if (!items.length) tb.appendChild(h(`<tr><td colspan="8" class="muted">このフォルダには動画がありません。上の「選ぶ…」で、動画の入っているフォルダを選んでください</td></tr>`));
    const badge = (ok, txt) => `<span class="badge ${ok ? "ok" : "warn"}">${txt}</span>`;
    for (const it of items) {
      const tr = h(`<tr><td class="pick"><input type="checkbox" ${it.done ? "disabled" : ""} aria-label="${esc(it.name)} を解析する"></td><td><b>${esc(it.name)}</b></td>
        <td class="r inl">${fmt(it.size_mb, 0)} MB</td><td class="muted small inl">${new Date(it.mtime * 1000).toLocaleString("ja-JP")}</td>
        <td data-l="基礎打ちの解析">${badge(it.drill_done, it.drill_done ? "済み" : it.drill_partial ? "途中まで" : "まだ")}${it.drill_old ? '<div class="muted small">前の数え方</div>' : ""}${
          it.drill_done && r.model && !it.drill_model ? '<div class="muted small">ふつうの見つけ方</div>' : ""}</td>
        <td data-l="コート合わせ">${it.has_calib ? badge(true, it.calib_provisional ? "仮の合わせ" : "あり") : '<span class="muted small">なし</span>'}</td>
        <td data-l="ショットの一覧">${it.has_calib ? badge(it.shots_done, it.shots_done ? "済み" : "まだ") : '<span class="muted small">—</span>'}</td>
        <td class="r"><button class="btn sm ${it.drill_done || it.shots_done ? "" : "ghost"}">${it.drill_done || it.shots_done ? "結果を見る" : "開く"}</button></td></tr>`);
      $("button", tr).onclick = async () => {
        if (await openVideo(it.path)) go(it.shots_done ? "shots" : it.drill_done ? "drill" : "home");
      };
      tr.dataset.path = it.path;
      tr.dataset.done = it.done ? "1" : ""; tr.dataset.drill = it.drill_done ? "1" : "";
      tb.appendChild(tr);
    }
    // 1 本に数分から数十分かかるので、最初はどれも選ばない。選んだ本数をボタンに出す
    let mins = null;                 // 動画ごとの目安。調べるのに数秒かかるので、表を出してから取ってくる
    const count = () => {
      const on = $$("tbody input:checked:not(:disabled)", c), n = on.length;
      const known = on.map((x) => (mins || {})[x.closest("tr").dataset.path]).filter((x) => x != null);
      $("#eta", c).textContent = !n ? "" : !mins ? "時間を調べています…"
        : known.length ? `目安 ${minutesText(known.reduce((a, b) => a + b, 0))}${known.length < n ? "以上" : ""}` : "";
      $("#go", c).disabled = !n;
      $("#go", c).textContent = n ? `選んだ ${n} 本を順に解析する` : "解析する動画に印を付けてください";
    };
    tb.onchange = count;
    const again = $("#again", c), box = (tr) => $("td.pick input", tr), rowsOf = () => $$("tbody tr", c).filter((tr) => tr.dataset.path);
    $("#all", c).onclick = () => { rowsOf().forEach((tr) => { if (!tr.dataset.done && !(again.checked && tr.dataset.drill)) box(tr).checked = true; }); count(); };
    count();
    let asked = 0;
    const times = (on) => {
      if (!nTodo && !again.checked) return;
      const k = ++asked;
      mins = null; count();
      const done = (q) => { if (k === asked) { mins = q.minutes || {}; count(); } };      // 待つ間に選び直したら、新しい方だけを出す
      api.get(`/api/queue/times?model=${on ? 1 : 0}&again=${again.checked ? 1 : 0}`).then(done, () => done({}));
    };
    // 済んだ動画の印を使えるようにする。解析し直しても、練習の種類と、打った側・打球を直した所は残る
    const setAgain = () => {
      rowsOf().filter((tr) => tr.dataset.done).forEach((tr) => { box(tr).disabled = !again.checked; if (!again.checked) box(tr).checked = false; });
      const names = items.map((x) => x.name), missing = want.filter((x) => !names.includes(x));
      $("#note", c).classList.toggle("hidden", !again.checked);
      $("#note", c).innerHTML = `印を付けた動画は、済んでいても基礎打ちの解析をはじめからやり直します。練習の種類と、画面で直した所は残ります。途中で止めた動画は、前の結果に戻ります。${missing.length
        ? `<br><b>このフォルダにない動画</b>：${missing.map(esc).join("、")}。上の「選ぶ…」で、その動画のあるフォルダを選んでください。` : ""}`;
      times(useModel());
    };
    const useModel = bindModelChoice(top, times);
    if (want.length) {              // 今の選び方と違う見つけ方・前の数え方の動画だけに、はじめから印を付ける
      const need = items.filter((x) => want.includes(x.name) && x.drill_done && (x.drill_old || (r.model && x.drill_model !== useModel()))).map((x) => x.path);
      setAgain();
      rowsOf().forEach((tr) => { if (need.includes(tr.dataset.path)) box(tr).checked = true; });
      count();
    }
    again.onchange = setAgain;
    $("#go", c).onclick = () => {
      const paths = $$("tbody tr", c).filter((tr) => { const x = $("input", tr); return x && x.checked && !x.disabled; })
        .map((tr) => tr.dataset.path);
      if (!paths.length) return toast("解析する動画を選んでください", "bad");
      Task.start("queue", { paths, model: useModel(), people: $("#people", top).checked, again: again.checked }, (okk) => {
        toast(okk ? "まとめて解析が終わりました" : "止めたか、うまくいかなかった動画があります（理由は画面の下に出ています）", okk ? "ok" : "bad");
        Task.video = null;          // 動画ごとの画面ではない
        Task.finished(true, "queue");
      }, `まとめて解析（${paths.length} 本）`);
    };
  },
};
