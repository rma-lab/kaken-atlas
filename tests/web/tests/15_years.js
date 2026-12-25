// 開始年度の範囲（2026-12-15、札の形は 12-20）: 左下の年度の札。押すとその年度、なぞると範囲。範囲外は灰色で残し、ホバー・クリック・タップに反応しない。検索と AND、
// なげなわは範囲内だけ数える、URL の ?fy= で開ける・他ビューへ引き継ぐ。スマホも同じ札。
// 環境変数 SHOT_DIR があれば画面も保存する（見た目の確認用）。
module.exports = async ({ browser, url, lib }) => {
  const out = [], Q = '重力波', NY = lib.FY_MAX - 2018, YMAX = lib.FY_MAX;   // 年度の札の数と最終年度
  const shot = async (p, n) => { if (process.env.SHOT_DIR) await p.screenshot({ path: `${process.env.SHOT_DIR}/${n}.png` }); };
  const settle = async (p) => { await p.waitForFunction(() => !plot._dbgYear().pending, { timeout: 10000 }); await lib.sleep(900); };
  const area = (p) => p.evaluate(() => { const r = document.getElementById('ka-yr-area').getBoundingClientRect(); return { x: r.left, y: r.top, w: r.width, h: r.height }; });
  const drag = async (p, x0, x1, y) => { await p.mouse.move(x0, y); await p.mouse.down(); for (let i = 1; i <= 6; i++) await p.mouse.move(x0 + (x1 - x0) * i / 6, y); await p.mouse.up(); await settle(p); };
  const year = (p) => p.evaluate(() => plot._dbgYear());
  for (const [label, view] of [['PC 2D', 'map2d'], ['PC 3D', 'map3d'], ['PC globe', 'globe']]) {
    const p = await lib.open(browser, url(`/${view}/`), 'pc');
    await lib.ready(p); await lib.sleep(1000); await lib.hideChrome(p);
    const s0 = await p.evaluate(() => ({ y: plot._dbgYear(), n: M.n, mask: searchMask }));
    out.push({ name: `${label} 既定は全期間、年度別の件数の合計が全件`, ok: !s0.y.on && s0.mask === null && s0.y.counts.length === NY && s0.y.counts.reduce((a, b) => a + b, 0) === s0.n, info: JSON.stringify(s0.y) });
    await shot(p, `${view}_all`);
    const r = await area(p), cw = r.w / NY, ty = r.y + 15;
    await drag(p, r.x + cw * 4.5, r.x + cw * 5.5, ty);       // 2023 から 2024 までなぞる
    const a = await p.evaluate(() => { let o = null, i = null, bad = 0, inN = 0; for (let g = 0; g < M.n; g++) { const inR = yearOf[g] === 4 || yearOf[g] === 5; if (inR) { inN++; i = g; } else o = g; if (!!searchMask[g] !== inR) bad++; }
      return { y: plot._dbgYear(), url: location.search, bad, inN, out: plot._dbgPointColor(o), inC: plot._dbgPointColor(i), inO: colorOf[i].match(/\d+/g).join(',') + ',255', txt: [...document.querySelectorAll('.ka-yr-y')].map((e) => e.getAttribute('aria-pressed')[0]).join(''), allShown: document.getElementById('ka-yr-all').offsetWidth > 0, hl: plot._dbgSearch().overlayN, direct: plot._dbgSearch().direct3d }; });
    const dim = view === 'map2d' ? '205,204,197,77' : '229,228,222,255';
    out.push({ name: `${label} なぞって 2023–2024、範囲外は灰色・範囲内は元の色、URL に ?fy=`, ok: a.y.a === 2023 && a.y.b === 2024 && a.bad === 0 && a.out === dim && a.inC === a.inO && a.url === '?fy=2023-2024' && a.txt === 'ffffttf'.padEnd(NY, 'f') && a.allShown && (view === 'map2d' || a.direct), info: JSON.stringify(a) });
    await shot(p, `${view}_2023-2024`);
    await drag(p, r.x + cw * 3.5, r.x + cw * 2.5, r.y + 15); // 右から左へなぞっても範囲になる
    const mv = await year(p);
    out.push({ name: `${label} 逆向きになぞっても範囲（2021–2022）`, ok: mv.a === 2021 && mv.b === 2022, info: `${mv.a}-${mv.b}` });
    await p.mouse.click(r.x + cw * 2.5, r.y + 15); await settle(p);                                       // 2021 だけ
    await drag(p, r.x + cw * 2.5, r.x + cw * 4.5, r.y + 15); await settle(p); const mv1 = await year(p);   // その年度をつかんで 2 年先へ
    await drag(p, r.x + cw * 4.5, r.x + cw * (NY - 0.1), r.y + 15); await settle(p); const mv2 = await year(p);   // 端まで
    await drag(p, r.x + cw * 3.5, r.x + cw * 2.5, r.y + 15); await settle(p); const mv3 = await year(p);   // 別の年度からなぞると新しい範囲
    out.push({ name: `${label} 選んだ 1 年度をつかんでなぞると年度がずれる、別の年度からは範囲`, ok: mv1.a === 2023 && mv1.b === 2023 && mv2.a === YMAX && mv2.b === YMAX && mv3.a === 2021 && mv3.b === 2022, info: `${mv1.a}-${mv1.b} → ${mv2.a}-${mv2.b} → ${mv3.a}-${mv3.b}` });
    const yy = async () => { await settle(p); const y = await year(p); return y.a + '-' + y.b; }, got = [];
    await drag(p, r.x + cw * 3.5, r.x + cw * 5.5, r.y + 15); got.push(await yy());   // 複数年: 右側をつかんで伸ばす → 2021-2024
    await drag(p, r.x + cw * 2.5, r.x + cw * 3.5, r.y + 15); got.push(await yy());   // 左側をつかんで縮める → 2022-2024
    await drag(p, r.x + cw * 5.5, r.x + cw * 3.5, r.y + 15); got.push(await yy());   // 右側を左端まで縮める → 2022 だけ
    out.push({ name: `${label} 複数年の範囲をつかんでなぞると、つかんだ側の端が伸び縮み`, ok: got.join() === '2021-2024,2022-2024,2022-2022', info: got.join(' → ') });
    const sh = [];                                                                    // 3 年度以上: 両端以外をつかむと幅を保って平行移動（2026-12-25）
    await drag(p, r.x + cw * 2.5, r.x + cw * 5.5, r.y + 15); sh.push(await yy());    // 範囲の外から 2021–2024 を作る（今は 2022 だけ）
    await drag(p, r.x + cw * 3.5, r.x + cw * 4.5, r.y + 15); sh.push(await yy());    // 中の 2022 をつかんで 1 年先へ → 2022-2025
    await drag(p, r.x + cw * 4.5, r.x + cw * (NY - 0.1), r.y + 15); sh.push(await yy());   // 右端まで引いても幅は変わらず端で止まる
    await drag(p, r.x + cw * (NY - 1.5), r.x + cw * 0.1, r.y + 15); sh.push(await yy());   // 左端まで
    await drag(p, r.x + cw * 0.5, r.x + cw * 1.5, r.y + 15); sh.push(await yy());    // 端の年度（2019）は従来どおり伸び縮み → 2020-2022
    out.push({ name: `${label} 3 年度以上の範囲は、中をつかむと幅を保って平行移動・端は伸び縮み`, ok: sh.join() === `2021-2024,2022-2025,${YMAX - 3}-${YMAX},2019-2022,2020-2022`, info: sh.join(' → ') });
    await p.evaluate(() => setYears(2, 3)); await settle(p);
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
    out.push({ name: `${label} 年度の札の上では下の点の吹き出しが出ない`, ok: await p.evaluate(() => document.getElementById('ka-tip').style.display === 'none') });
    // 検索と AND。棒は範囲外の年度も数える
    const s = await p.evaluate((q) => { runSearch(q); let t = 0, both = 0; for (let g = 0; g < M.n; g++) if (textMask[g]) { t++; if (!yearOut(g)) both++; } const d = plot._dbgSearch(); return { bars: document.getElementById('ka-yr-bars').style.height === '14px', hits: d.hits, n: d.overlayN, t, both, sum: plot._dbgYear().counts.reduce((a, b) => a + b, 0), url: location.search }; }, Q);
    out.push({ name: `${label} 検索は年度の範囲内だけが該当、棒は検索中だけ出て全年度の推移`, ok: s.bars && s.hits === s.both && s.n === s.both && s.both > 0 && s.both < s.t && s.sum === s.t && s.url === `?q=${encodeURIComponent(Q)}&fy=2021-2022`, info: JSON.stringify(s) });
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
    await p.mouse.click(r.x + cw * (NY - 0.5), r.y + 15); await settle(p); const one = await year(p);
    await shot(p, `${view}_last`);
    await p.mouse.click(r.x + cw * (NY - 0.5), r.y + 15); await settle(p); const all = await year(p);
    out.push({ name: `${label} 年度を押すとその年度だけ、もう一度で全期間（色も戻る）`, ok: one.a === YMAX && one.b === YMAX && !all.on && await p.evaluate(() => searchMask === null && location.search === '' && plot._dbgPointColor(0) === colorOf[0].match(/\d+/g).join(',') + ',255'), info: `${one.a}-${one.b} → ${all.a}-${all.b}` });
    const tip = await p.evaluate(() => ({ t: document.querySelector('.ka-yr-y[data-i="1"]').title, want: '2020: ' + plot._dbgYear().counts[1].toLocaleString('en-US') + '件', bars: document.getElementById('ka-yr-bars').offsetHeight, all: document.getElementById('ka-yr-all').offsetWidth, label: document.getElementById('ka-year').getAttribute('aria-label') }));
    out.push({ name: `${label} 年度の件数はツールチップに、検索なし・全期間では棒と「全期間」を出さない`, ok: tip.t === tip.want && tip.bars === 0 && tip.all === 0 && tip.label === '開始年度', info: JSON.stringify(tip) });
    // 再生: 1 年度ずつ最後まで進んで止まる。各コマで地図の色が追いつく
    await p.click('#ka-yr-play'); const seen = []; let lag = 0, fin = false;
    for (let i = 0; i < 100; i++) { const y = await p.evaluate(() => { const y = plot._dbgYear(); let g = 0; if (searchMask) while (!searchMask[g]) g++; return { a: y.a, b: y.b, on: y.on, playing: y.playing, ok: !y.pending && searchMask && yearOf[g] === yr0 }; }); if (y.on && y.ok && !seen.includes(y.a)) seen.push(y.a); if (y.on && y.a !== y.b) lag++; if (!y.playing) { if (i < 0 || fin) break; fin = true; await lib.sleep(600); continue; } await lib.sleep(100); }  // 止まった直後は最後の年度の色がまだ追いついていないことがあるので、少し待ってもう一度だけ見る
    out.push({ name: `${label} 再生で 2019〜最終年度を 1 年度ずつ進んで止まる`, ok: lag === 0 && seen.join() === Array.from({ length: NY }, (_, i) => 2019 + i).join(), info: seen.join() });
    await settle(p); await p.evaluate(() => setYears(0, 2)); await settle(p); await p.click('#ka-yr-play'); await lib.sleep(300); const w1 = await year(p); await p.click('#ka-yr-play'); await lib.sleep(1600); const w2 = await year(p);
    out.push({ name: `${label} 範囲を絞って再生すると幅を保って進み、もう一度押すと止まる`, ok: w1.a === 2020 && w1.b === 2022 && w1.playing && !w2.playing && w2.a === 2020, info: `${w1.a}-${w1.b}` });
    await p.click('#ka-yr-all'); await settle(p);
    await p.focus('.ka-yr-y[data-i="1"]'); await p.keyboard.press('Enter'); await settle(p); const k1 = await year(p);
    await p.keyboard.press('ArrowRight'); await p.keyboard.press('ArrowRight'); await p.keyboard.down('Shift'); await p.keyboard.press('Enter'); await p.keyboard.up('Shift'); await settle(p); const k2 = await year(p);
    out.push({ name: `${label} キーボード: Enter でその年度、左右で移動、Shift+Enter で範囲を広げる`, ok: k1.a === 2020 && k1.b === 2020 && k2.a === 2020 && k2.b === 2022, info: `${k1.a}-${k1.b} → ${k2.a}-${k2.b}` });
    const r9 = await area(p);
    out.push({ name: `${label} 範囲を変えても年度の並びの位置と幅が動かない`, ok: r9.x === r.x && r9.w === r.w, info: `${r.w} → ${r9.w}` });
    out.push({ name: `${label} 年度: コンソールにエラーなし`, ok: p._errors.length === 0, info: p._errors.join(' / ').slice(0, 200) });
    await p.close();
  }
  // ?q= と ?fy= で開き、他のビューへ引き継ぐ（英語版）
  const p = await lib.open(browser, url(`/en/map2d/?q=${encodeURIComponent(Q)}&fy=2020-2022`), 'pc');
  await lib.ready(p); await lib.sleep(1500);
  const st = () => p.evaluate(() => Object.assign(plot._dbgSearch(), { y: plot._dbgYear(), url: location.search, label: document.getElementById('ka-year').getAttribute('aria-label') + ' ' + document.getElementById('ka-year').textContent, fits: document.getElementById('ka-yr-all').getBoundingClientRect().right <= document.getElementById('ka-year').getBoundingClientRect().right }));
  const e1 = await st(); await shot(p, 'en_2d');
  const want = `?q=${encodeURIComponent(Q)}&fy=2020-2022`;
  out.push({ name: 'en 2D ?q=&fy= で開くと両方が効く・英語の表示', ok: e1.active && e1.hits > 10 && e1.y.a === 2020 && e1.y.b === 2022 && e1.url === want && /^Start year 2019/.test(e1.label) && /All years/.test(e1.label) && e1.fits && !/[぀-ヿ一-鿿]/.test(e1.label), info: JSON.stringify(e1) });
  await Promise.all([p.waitForNavigation({ waitUntil: 'load' }), p.evaluate(() => document.querySelector('a[data-view="globe"]').click())]);
  await lib.ready(p); await lib.sleep(2500); const e2 = await st();
  out.push({ name: 'en 2D → 球面へ移っても検索と年度が続く', ok: e2.hits === e1.hits && e2.y.a === 2020 && e2.y.b === 2022 && e2.url === want && e2.direct3d && p._errors.length === 0, info: JSON.stringify(e2) });
  await p.close();
  // スマホ: 札 → スライダー。範囲外はタップに反応しない
  for (const view of ['map2d', 'globe']) {
    const q = await lib.open(browser, url(`/${view}/`), 'phone');
    await lib.ready(q); await lib.sleep(1000); await lib.hideChrome(q); await shot(q, `phone_${view}_all`);
    const lab = await q.evaluate(() => { const es = [...document.querySelectorAll('.ka-yr-y')], R = document.getElementById('ka-year').getBoundingClientRect(); return { t: es.map((e) => e.textContent).join(' '), aria: es[0].getAttribute('aria-label'), title: es[0].title.slice(0, 4), fit: es.every((e) => e.scrollWidth <= e.clientWidth), in: R.right <= window.innerWidth }; });
    out.push({ name: `phone ${view} 年度の文字は「’19」の形で枠に収まる（説明と読み上げは 4 桁）`, ok: /^’19 ’20 /.test(lab.t) && !/20\d\d/.test(lab.t) && lab.aria === '2019' && lab.title === '2019' && lab.fit && lab.in, info: JSON.stringify(lab) });
    const r = await area(q); await q.touchscreen.tap(r.x + r.w / NY * 4.5, r.y + 15); await settle(q); await shot(q, `phone_${view}_one`);
    const y = await year(q);
    const t = await q.evaluate(() => { const b = document.getElementById('ka-year').getBoundingClientRect(); let w = 0, n = 0; for (let x = 60; x < 340; x += 40) for (let yy = 150; yy < 600; yy += 50) { const g = is3d ? pickGid(nearestGid3d(x, yy, 14), [x, yy]) : nearestGid(x, yy); if (g !== null) { n++; if (yearOut(g)) w++; } } return { w, n, all: document.getElementById('ka-yr-all').offsetWidth > 0, inView: b.left >= 0 && b.bottom <= innerHeight && b.right <= innerWidth, sel: getSelection().toString() }; });
    out.push({ name: `phone ${view} 年度を押して 1 年度に絞れる、札は画面に収まる、範囲外はタップに反応しない`, ok: y.a === 2023 && y.b === 2023 && t.n > 5 && t.w === 0 && t.all && t.inView && t.sel === '' && q._errors.length === 0, info: JSON.stringify(t) + q._errors.join('') });
    // なぞって範囲（タッチ）
    await q.touchscreen.touchStart(r.x + r.w / NY * 1.5, r.y + 15); for (let i = 1; i <= 5; i++) await q.touchscreen.touchMove(r.x + r.w / NY * (1.5 + 2 * i / 5), r.y + 15); await q.touchscreen.touchEnd(); await settle(q);
    const y2 = await year(q);
    out.push({ name: `phone ${view} 指でなぞると範囲（2020–2022）`, ok: y2.a === 2020 && y2.b === 2022, info: `${y2.a}-${y2.b}` });
    await q.touchscreen.touchStart(r.x + r.w / NY * 3.5, r.y + 15); for (let i = 1; i <= 5; i++) await q.touchscreen.touchMove(r.x + r.w / NY * (3.5 + i / 5), r.y + 15); await q.touchscreen.touchEnd(); await settle(q);
    const y4 = await year(q);
    out.push({ name: `phone ${view} 範囲の右側を指でつかんで伸ばす（2020–2023）`, ok: y4.a === 2020 && y4.b === 2023, info: `${y4.a}-${y4.b}` });
    await q.touchscreen.tap(r.x + r.w / NY * 5.5, r.y + 15); await settle(q);
    await q.touchscreen.touchStart(r.x + r.w / NY * 5.5, r.y + 15); for (let i = 1; i <= 5; i++) await q.touchscreen.touchMove(r.x + r.w / NY * (5.5 - 2 * i / 5), r.y + 15); await q.touchscreen.touchEnd(); await settle(q);
    const y3 = await year(q);
    out.push({ name: `phone ${view} 選んだ 1 年度を指でつかんでずらす（2024 → 2022）`, ok: y3.a === 2022 && y3.b === 2022, info: `${y3.a}-${y3.b}` });
    await q.close();
  }
  return out;
};
