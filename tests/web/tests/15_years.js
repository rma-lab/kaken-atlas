// 開始年度の範囲（2026-12-15）: 左下のスライダー。範囲外は灰色で残し、ホバー・クリック・タップに反応しない。検索と AND、
// なげなわは範囲内だけ数える、URL の ?fy= で開ける・他ビューへ引き継ぐ。スマホは左下の札 → スライダー。
// 環境変数 SHOT_DIR があれば画面も保存する（見た目の確認用）。
module.exports = async ({ browser, url, lib }) => {
  const out = [], Q = '重力波';
  const shot = async (p, n) => { if (process.env.SHOT_DIR) await p.screenshot({ path: `${process.env.SHOT_DIR}/${n}.png` }); };
  const settle = async (p) => { await p.waitForFunction(() => !plot._dbgYear().pending, { timeout: 10000 }); await lib.sleep(900); };
  const area = (p) => p.evaluate(() => { const r = document.getElementById('ka-yr-area').getBoundingClientRect(); return { x: r.left, y: r.top, w: r.width, h: r.height }; });
  const drag = async (p, x0, x1, y) => { await p.mouse.move(x0, y); await p.mouse.down(); for (let i = 1; i <= 6; i++) await p.mouse.move(x0 + (x1 - x0) * i / 6, y); await p.mouse.up(); await settle(p); };
  const year = (p) => p.evaluate(() => plot._dbgYear());
  for (const [label, view] of [['PC 2D', 'map2d'], ['PC 3D', 'map3d'], ['PC globe', 'globe']]) {
    const p = await lib.open(browser, url(`/${view}/`), 'pc');
    await lib.ready(p); await lib.sleep(1000); await lib.hideChrome(p);
    const s0 = await p.evaluate(() => ({ y: plot._dbgYear(), n: M.n, mask: searchMask }));
    out.push({ name: `${label} 既定は全期間、年度別の件数の合計が全件`, ok: !s0.y.on && s0.mask === null && s0.y.counts.length === 7 && s0.y.counts.reduce((a, b) => a + b, 0) === s0.n, info: JSON.stringify(s0.y) });
    await shot(p, `${view}_all`);
    const r = await area(p), cw = r.w / 7, ty = r.y + 34;
    await drag(p, r.x, r.x + cw * 4, ty);                    // 始めのつまみ → 2023
    await drag(p, r.x + r.w, r.x + cw * 6, ty);              // 終わりのつまみ → 2024
    const a = await p.evaluate(() => { let o = null, i = null, bad = 0, inN = 0; for (let g = 0; g < M.n; g++) { const inR = yearOf[g] === 4 || yearOf[g] === 5; if (inR) { inN++; i = g; } else o = g; if (!!searchMask[g] !== inR) bad++; }
      return { y: plot._dbgYear(), url: location.search, bad, inN, out: plot._dbgPointColor(o), inC: plot._dbgPointColor(i), inO: colorOf[i].match(/\d+/g).join(',') + ',255', txt: document.getElementById('ka-yr-n').textContent, hl: plot._dbgSearch().overlayN, direct: plot._dbgSearch().direct3d }; });
    const dim = view === 'map2d' ? '205,204,197,77' : '229,228,222,255';
    out.push({ name: `${label} 両端のつまみで 2023–2024、範囲外は灰色・範囲内は元の色、URL に ?fy=`, ok: a.y.a === 2023 && a.y.b === 2024 && a.bad === 0 && a.out === dim && a.inC === a.inO && a.url === '?fy=2023-2024' && a.txt === a.inN.toLocaleString('ja-JP') + '件' && (view === 'map2d' || a.direct), info: JSON.stringify(a) });
    await shot(p, `${view}_2023-2024`);
    await drag(p, r.x + cw * 5, r.x + cw * 3, r.y + 15);     // 間をつかんで 2 年前へ
    const mv = await year(p);
    out.push({ name: `${label} 間をつかむと幅を保って移動（2021–2022）`, ok: mv.a === 2021 && mv.b === 2022, info: `${mv.a}-${mv.b}` });
    // ホバー: 画面内を動かして、出た吹き出しがすべて範囲内。範囲外の点の真上でも範囲外は出ない
    const pts = await p.evaluate((v) => { const R = plot.getBoundingClientRect(), o = []; for (let g = 11; g < M.n && o.length < 40; g += 997) { if (!yearOut(g)) continue; const xy = v === 'map2d' ? projected(g) : project3d(g); if (xy && xy[0] > 320 && xy[0] < R.right - 260 && xy[1] > 110 && xy[1] < R.bottom - 130) o.push([xy[0], xy[1]]); } return o; }, view);
    let shown = 0, wrong = 0;
    for (const [x, y] of pts) { await p.mouse.move(x, y); await lib.sleep(60); const h = await p.evaluate(() => ({ on: document.getElementById('ka-tip').style.display !== 'none', out: hoveredGid !== null && yearOut(hoveredGid) })); if (h.on) shown++; if (h.out) wrong++; }
    out.push({ name: `${label} ホバーは範囲内の点だけに反応`, ok: pts.length > 10 && shown > 0 && wrong === 0, info: `位置 ${pts.length}、吹き出し ${shown}、範囲外 ${wrong}` });
    const hv = await p.evaluate(() => { const r = plot.getBoundingClientRect(), cx = r.left + r.width / 2, cy = r.top + r.height / 2; const t0 = performance.now(); for (let i = 0; i < 20; i++) searchHover(cx + i, cy); return (performance.now() - t0) / 20; });
    out.push({ name: `${label} ホバー判定が 16ms 未満`, ok: hv < 16, info: hv.toFixed(1) + 'ms' });
    if (pts.length) { await p.mouse.move(pts[0][0], pts[0][1]); await lib.sleep(80); await p.mouse.click(pts[0][0], pts[0][1]); await lib.sleep(900); const c = await p.evaluate(() => ({ sel: selGid, out: selGid !== null && yearOut(selGid) })); out.push({ name: `${label} クリックで範囲外の点は選ばれない`, ok: !c.out, info: JSON.stringify(c) }); await p.keyboard.press('Escape'); }
    const pan = await p.evaluate(() => { const r = document.getElementById('ka-year').getBoundingClientRect(); return [r.left + 30, r.top + 12]; });
    await p.mouse.move(pan[0], pan[1]); await lib.sleep(120);
    out.push({ name: `${label} スライダーの上では下の点の吹き出しが出ない`, ok: await p.evaluate(() => document.getElementById('ka-tip').style.display === 'none') });
    // 検索と AND。棒は範囲外の年度も数える
    const s = await p.evaluate((q) => { runSearch(q); let t = 0, both = 0; for (let g = 0; g < M.n; g++) if (textMask[g]) { t++; if (!yearOut(g)) both++; } const d = plot._dbgSearch(); return { hits: d.hits, n: d.overlayN, t, both, sum: plot._dbgYear().counts.reduce((a, b) => a + b, 0), url: location.search }; }, Q);
    out.push({ name: `${label} 検索は年度の範囲内だけが該当、棒は全年度の推移`, ok: s.hits === s.both && s.n === s.both && s.both > 0 && s.both < s.t && s.sum === s.t && s.url === `?q=${encodeURIComponent(Q)}&fy=2021-2022`, info: JSON.stringify(s) });
    await lib.sleep(700); await shot(p, `${view}_search`);
    if (view === 'map2d') {
      const l = await p.evaluate(() => { const r = plot._fullLayout; lassoData = [[r.xaxis.range[0], r.yaxis.range[0]], [r.xaxis.range[1], r.yaxis.range[0]], [r.xaxis.range[1], r.yaxis.range[1]], [r.xaxis.range[0], r.yaxis.range[1]]]; lassoRender(); lassoResummarize(); const a = selPanel.getBoundingClientRect(), b = document.getElementById('ka-year').getBoundingClientRect(); return { t: selPanel.textContent.slice(0, 60), above: a.bottom <= b.top }; });
      out.push({ name: 'PC 2D なげなわは範囲内の該当だけ数え、見出しに年度。パネルはスライダーの上', ok: l.t.startsWith(`選択: ${s.both}件`) && l.t.includes('開始年度 2021–2022') && l.above, info: JSON.stringify(l) });
      await shot(p, 'map2d_lasso'); await p.evaluate(() => closeSelPanel());
    }
    // 検索中の切替は残像つき: 前の年度だけの点が薄れ、終わると色が本来の状態に戻る（範囲内の該当は元の色、ほかは灰色）
    const t0 = await p.evaluate(() => { const before = new Set(hlGids); setYears(4, 6); return new Promise((res) => setTimeout(() => { const d = plot._dbgYear().trail; res({ d, out: d && TR.out.every((g) => before.has(g) && yearOut(g)), inn: d && TR.inn.every((g) => !yearOut(g) && textMask[g]) }); }, 500)); });
    await shot(p, `${view}_trail`); await settle(p);
    const t1 = await p.evaluate(() => { const g = hlGids[0], o = searchMask.indexOf(0); return { d: plot._dbgYear().trail, grey: TR.grey, n: hlGids.length, hits: searchHits, inC: plot._dbgPointColor(g), inO: colorOf[g].match(/\d+/g).join(',') + ',255', out: plot._dbgPointColor(o) }; });
    out.push({ name: `${label} 検索中の年度の切替は残像つき、終わると本来の色`, ok: !!t0.d && t0.d[0] > 0 && t0.d[1] > 0 && t0.out && t0.inn && t1.d === null && !t1.grey && t1.n === t1.hits && t1.inC === t1.inO && t1.out === dim, info: JSON.stringify({ t0, t1 }) });
    // 残像の途中で検索を解除しても残らない
    await p.evaluate(() => setYears(2, 3)); await lib.sleep(300);
    await p.evaluate(() => resetSearch()); await lib.sleep(700);
    const cl = await p.evaluate(() => ({ on: plot._dbgYear().on, mask: !!searchMask, url: location.search, hl: plot._dbgSearch().overlayN }));
    out.push({ name: `${label} 検索を解除しても年度の範囲は残る`, ok: cl.on && cl.mask && cl.url === '?fy=2021-2022' && cl.hl === 0, info: JSON.stringify(cl) });
    await p.mouse.click(r.x + cw * 6.5, r.y + 15); await settle(p); const one = await year(p);
    await shot(p, `${view}_2025`);
    await p.mouse.click(r.x + cw * 6.5, r.y + 15); await settle(p); const all = await year(p);
    out.push({ name: `${label} 棒のクリックでその年度だけ、もう一度で全期間（色も戻る）`, ok: one.a === 2025 && one.b === 2025 && !all.on && await p.evaluate(() => searchMask === null && location.search === '' && plot._dbgPointColor(0) === colorOf[0].match(/\d+/g).join(',') + ',255'), info: `${one.a}-${one.b} → ${all.a}-${all.b}` });
    // 棒にマウスを載せると見出しにその年度と件数、外すと範囲に戻る
    const head = () => p.evaluate(() => document.getElementById('ka-yr-range').textContent + ' ' + document.getElementById('ka-yr-n').textContent);
    await p.mouse.move(r.x + cw * 1.5, r.y + 15); const h1 = await head(); await p.mouse.move(700, 300); const h2 = await head();
    out.push({ name: `${label} 棒にマウスを載せると見出しにその年度と件数`, ok: h1 === '2020 31,284件' && h2 === '2019–2025 206,078件', info: `${h1} → ${h2}` });
    // 再生: 1 年度ずつ最後まで進んで止まる。各コマで地図の色が追いつく
    await p.click('#ka-yr-play'); const seen = []; let lag = 0;
    for (let i = 0; i < 100; i++) { const y = await p.evaluate(() => { const y = plot._dbgYear(); let g = 0; if (searchMask) while (!searchMask[g]) g++; return { a: y.a, b: y.b, on: y.on, playing: y.playing, ok: !y.pending && searchMask && yearOf[g] === yr0 }; }); if (y.on && y.ok && !seen.includes(y.a)) seen.push(y.a); if (y.on && y.a !== y.b) lag++; if (!y.playing) break; await lib.sleep(100); }
    out.push({ name: `${label} 再生で 2019〜2025 を 1 年度ずつ進んで止まる`, ok: lag === 0 && seen.join() === '2019,2020,2021,2022,2023,2024,2025', info: seen.join() });
    await settle(p); await p.evaluate(() => setYears(0, 2)); await settle(p); await p.click('#ka-yr-play'); await lib.sleep(300); const w1 = await year(p); await p.click('#ka-yr-play'); await lib.sleep(1600); const w2 = await year(p);
    out.push({ name: `${label} 範囲を絞って再生すると幅を保って進み、もう一度押すと止まる`, ok: w1.a === 2020 && w1.b === 2022 && w1.playing && !w2.playing && w2.a === 2020, info: `${w1.a}-${w1.b}` });
    await p.click('#ka-yr-all'); await settle(p);
    await p.focus('.ka-yr-th[data-h="0"]'); await p.keyboard.press('ArrowRight'); await settle(p); const k = await year(p);
    out.push({ name: `${label} つまみは矢印キーでも動く`, ok: k.a === 2020 && k.b === 2025, info: `${k.a}-${k.b}` });
    const r9 = await area(p);
    out.push({ name: `${label} 件数の桁が変わってもスライダーの位置と幅が動かない`, ok: r9.x === r.x && r9.w === r.w, info: `${r.w} → ${r9.w}` });
    out.push({ name: `${label} 年度: コンソールにエラーなし`, ok: p._errors.length === 0, info: p._errors.join(' / ').slice(0, 200) });
    await p.close();
  }
  // ?q= と ?fy= で開き、他のビューへ引き継ぐ（英語版）
  const p = await lib.open(browser, url(`/en/map2d/?q=${encodeURIComponent(Q)}&fy=2020-2022`), 'pc');
  await lib.ready(p); await lib.sleep(1500);
  const st = () => p.evaluate(() => Object.assign(plot._dbgSearch(), { y: plot._dbgYear(), url: location.search, label: document.getElementById('ka-year').textContent, fits: document.getElementById('ka-yr-all').getBoundingClientRect().right <= document.getElementById('ka-year').getBoundingClientRect().right }));
  const e1 = await st(); await shot(p, 'en_2d');
  const want = `?q=${encodeURIComponent(Q)}&fy=2020-2022`;
  out.push({ name: 'en 2D ?q=&fy= で開くと両方が効く・英語の表示', ok: e1.active && e1.hits > 10 && e1.y.a === 2020 && e1.y.b === 2022 && e1.url === want && /start year/.test(e1.label) && e1.fits && !/[぀-ヿ一-鿿]/.test(e1.label), info: JSON.stringify(e1) });
  await Promise.all([p.waitForNavigation({ waitUntil: 'load' }), p.evaluate(() => document.querySelector('a[data-view="globe"]').click())]);
  await lib.ready(p); await lib.sleep(2500); const e2 = await st();
  out.push({ name: 'en 2D → 球面へ移っても検索と年度が続く', ok: e2.hits === e1.hits && e2.y.a === 2020 && e2.y.b === 2022 && e2.url === want && e2.direct3d && p._errors.length === 0, info: JSON.stringify(e2) });
  await p.close();
  // スマホ: 札 → スライダー。範囲外はタップに反応しない
  for (const view of ['map2d', 'globe']) {
    const q = await lib.open(browser, url(`/${view}/`), 'phone');
    await lib.ready(q); await lib.sleep(1000); await lib.hideChrome(q); await shot(q, `phone_${view}_pill`);
    const c0 = await q.evaluate(() => document.getElementById('ka-year').style.display);
    await q.tap('#ka-yr-pill'); await lib.sleep(300);
    const r = await area(q); await q.touchscreen.tap(r.x + r.w / 7 * 4.5, r.y + 15); await settle(q); await shot(q, `phone_${view}_open`);
    const y = await year(q);
    await q.tap('#ka-yr-close'); await lib.sleep(200);
    const t = await q.evaluate(() => { const b = document.getElementById('ka-yr-pill').getBoundingClientRect(); let w = 0, n = 0; for (let x = 60; x < 340; x += 40) for (let yy = 150; yy < 600; yy += 50) { const g = is3d ? pickGid(nearestGid3d(x, yy, 14), [x, yy]) : nearestGid(x, yy); if (g !== null) { n++; if (yearOut(g)) w++; } } return { w, n, pill: document.getElementById('ka-yr-pill').textContent, inView: b.left >= 0 && b.bottom <= innerHeight && b.right <= innerWidth }; });
    out.push({ name: `phone ${view} 札から開いて 1 年度に絞れる、範囲外はタップに反応しない`, ok: c0 === 'none' && y.a === 2023 && y.b === 2023 && t.n > 5 && t.w === 0 && t.pill === '開始年度 2023' && t.inView && q._errors.length === 0, info: JSON.stringify(t) + q._errors.join('') });
    await q.close();
  }
  return out;
};
