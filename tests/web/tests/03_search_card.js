// 検索（2026-12-10 仕様）: Enter で該当以外が灰色になり件数が出る、一覧や輪のトレースは無い、× で元の色に戻る、
// 1 件に絞れると飛んでカードが出る（スマホ 3D/球面はカメラが点へ、PC 2D はカードの縁と見出しが点の色）。
// PC 2D ではさらに、なげなわが検索中は該当だけを数える、タップ判定が該当点を優先する、?q= で開ける（英語版）。
const { PNG } = require('pngjs');
const plot3dDirect = (st) => st.direct3d === true;
function meanColor(png, x0, y0, w, h) { let r = 0, g = 0, b = 0, n = 0; for (let y = y0; y < y0 + h; y++) for (let x = x0; x < x0 + w; x++) { const i = (y * png.width + x) * 4; r += png.data[i]; g += png.data[i + 1]; b += png.data[i + 2]; n++; } return [r / n, g / n, b / n].map(Math.round); }
module.exports = async ({ browser, url, lib }) => {
  const out = [];
  const Q = '重力波', AWARD = '23K28479';
  for (const [label, view, device] of [['phone globe', 'globe', 'phone'], ['phone 3D', 'map3d', 'phone'], ['PC 2D', 'map2d', 'pc']]) {
    const p = await lib.open(browser, url(`/${view}/`), device);
    await lib.ready(p); await lib.sleep(800);
    const n0 = await p.evaluate(() => plot.data.length);
    // 3D・球面: 描画の確認は画面中央の画素の平均色で（色バッファを直接書くので Plotly のデータには出ない）
    const shotMean = async () => { if (view === 'map2d') return null; const vp = p.viewport(); const png = PNG.sync.read(Buffer.from(await p.screenshot())); const s = vp.deviceScaleFactor || 1; return meanColor(png, Math.round(vp.width * 0.35 * s), Math.round(vp.height * 0.4 * s), Math.round(vp.width * 0.3 * s), Math.round(vp.height * 0.2 * s)); };
    const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    const m0 = await shotMean();
    // 入力だけでは何も起きない（逐次検索なし）
    await p.click('#ka-q'); await p.type('#ka-q', Q); await lib.sleep(700);
    const pre = await p.evaluate(() => ({ active: plot._dbgSearch().active, count: document.getElementById('ka-q-count').style.display }));
    await p.keyboard.press('Enter'); await lib.sleep(1500);
    const st = await p.evaluate(() => {
      const d = plot._dbgSearch();
      let hit = null, non = null; for (let g = 0; g < M.n; g++) { if (searchMask[g] && hit === null) hit = g; if (!searchMask[g] && non === null) non = g; if (hit !== null && non !== null) break; }
      const col = (g) => plot._dbgPointColor(g);  // 描画側に渡っている色 'r,g,b,a'
      const rgba = (str) => { const m = String(str).match(/[\d.]+/g); return m.length === 3 ? m.join(',') + ',255' : m.slice(0, 3).join(',') + ',' + Math.round(+m[3] * 255); };
      return { hits: d.hits, dim: rgba(d.dim), direct3d: d.direct3d, hitCol: col(hit), hitOrig: rgba(colorOf[hit]), nonCol: col(non), nTraces: plot.data.length,
               overlayN: d.overlayN, hlAtHit: plot._dbgHlAt(hit), canvas: !!document.getElementById('ka-hl') && document.getElementById('ka-hl').style.display === 'block',
               canvasAligned: (() => { const c = document.getElementById('ka-hl'); if (!c) return false; const a = c.getBoundingClientRect(), b = plot.getBoundingClientRect(); return Math.abs(a.left - b.left) < 1 && Math.abs(a.top - b.top) < 1 && Math.abs(a.width - b.width) < 2; })(),
               tipMiss: (renderTip(non, M.traces[traceOf[non]]), tip.innerHTML.indexOf('data-miss') >= 0),
               tipHit: (renderTip(hit, M.traces[traceOf[hit]]), tip.innerHTML.indexOf('data-miss') >= 0),
               count: document.getElementById('ka-q-count').textContent, shown: document.getElementById('ka-q-count').style.display, url: location.search,
               focused: document.activeElement === document.getElementById('ka-q'), card: document.getElementById('ka-card').style.display };
    });
    out.push({ name: `${label} Enter まで何も起きない`, ok: !pre.active && pre.count === 'none' });
    out.push({ name: `${label} 検索すると URL に ?q= が入る`, ok: st.url === '?q=' + encodeURIComponent(Q), info: st.url });
    out.push({ name: `${label} Enter で該当以外が灰色・件数表示`, ok: st.hits > 100 && st.hitCol === st.hitOrig && st.nonCol === st.dim && st.shown === 'block' && st.count.indexOf(String(st.hits).replace(/\B(?=(\d{3})+(?!\d))/g, ',')) === 0 && st.card === 'none', info: JSON.stringify(st) });
    out.push({ name: `${label} 該当点をキャンバス層に強調（トレースは増えない・該当点の位置に描かれている）`, ok: st.nTraces === n0 && st.overlayN === st.hits && st.canvas && st.canvasAligned && st.hlAtHit > 0, info: JSON.stringify({ n0, nTraces: st.nTraces, overlayN: st.overlayN, hlAtHit: st.hlAtHit, canvas: st.canvas, aligned: st.canvasAligned }) });
    out.push({ name: `${label} ツールチップ: 非該当に「検索の該当外」の札、該当には無し`, ok: st.tipMiss && !st.tipHit, info: `miss=${st.tipMiss} hit=${st.tipHit}` });
    if (view !== 'map2d') {
      const m1 = await shotMean(); const dimRgb = st.dim.split(',').slice(0, 3).map(Number);
      out.push({ name: `${label} 画面の点が灰色に描かれる（色バッファ直接。中央の平均色が灰色に寄る）`, ok: plot3dDirect(st) && dist(m1, dimRgb) < 12 && dist(m0, dimRgb) > 40, info: JSON.stringify({ before: m0, after: m1, dim: dimRgb, direct: st.direct3d }) });
    }
    await p.evaluate(() => hoverNone());
    if (device === 'phone') out.push({ name: `${label} Enter でキーボードを畳む`, ok: !st.focused });
    if (device === 'phone') {
      // 3D・球面の検索中: 該当から離れた灰色の点をタップしても反応しない。該当点をタップするとその課題のカード
      const pts = await p.evaluate(() => {
        const P = proj3dSetup(); const hits = []; for (let g = 0; g < M.n; g++) if (searchMask[g]) { const xy = project3d(g, P); if (xy) hits.push([g, xy[0], xy[1]]); }
        let grey = null; for (let g = 0; g < M.n && !grey; g += 3) { if (searchMask[g]) continue; const xy = project3d(g, P); if (!xy || xy[1] < 120) continue; let dmin = 1e9; for (const h of hits) { const d = Math.hypot(h[1] - xy[0], h[2] - xy[1]); if (d < dmin) dmin = d; } if (dmin > 40) grey = { g, x: xy[0], y: xy[1], dmin: Math.round(dmin) }; }
        const h0 = hits.find((h) => h[2] > 120); return { grey, hit: h0 ? { g: h0[0], x: h0[1], y: h0[2], award: getRow(h0[0]) && getRow(h0[0])[0] } : null };
      });
      if (pts.grey) { await p.touchscreen.tap(pts.grey.x, pts.grey.y); await lib.sleep(900); }
      const c1 = await p.evaluate(() => document.getElementById('ka-card').style.display);
      out.push({ name: `${label} 検索中は灰色の点をタップしても反応しない`, ok: !!pts.grey && c1 === 'none', info: JSON.stringify(pts.grey) });
      if (pts.hit) { await p.touchscreen.tap(pts.hit.x, pts.hit.y); await lib.sleep(1200); }
      const c2 = await p.evaluate(() => ({ card: document.getElementById('ka-card').style.display, award: plot._dbgView().sel !== null && getRow(plot._dbgView().sel) ? getRow(plot._dbgView().sel)[0] : null, isHit: plot._dbgView().sel !== null && !!searchMask[plot._dbgView().sel] }));
      out.push({ name: `${label} 該当点のタップでカード（該当の課題）`, ok: !!pts.hit && c2.card === 'block' && c2.isHit, info: JSON.stringify({ tapped: pts.hit && pts.hit.award, got: c2.award }) });
      await p.keyboard.press('Escape'); await p.evaluate(() => clearSelection()); await lib.sleep(300);
    }
    // × で解除 → 元の色
    await p.click('#ka-q-clear'); await lib.sleep(1200);
    const cl = await p.evaluate(() => { const d = plot._dbgSearch(); const hl = document.getElementById('ka-hl'); const m = colorOf[0].match(/\d+/g); return { url: location.search, active: d.active, col0: plot._dbgPointColor(0), orig0: m.join(',') + ',255', shown: document.getElementById('ka-q-count').style.display, val: document.getElementById('ka-q').value, nTraces: plot.data.length, overlayN: d.overlayN, canvasHidden: !hl || hl.style.display === 'none' }; });
    out.push({ name: `${label} × で解除（元の色・件数と強調が消える）`, ok: !cl.active && cl.url === '' && cl.col0 === cl.orig0 && cl.shown === 'none' && cl.val === '' && cl.nTraces === n0 && cl.overlayN === 0 && cl.canvasHidden, info: JSON.stringify(cl) });
    if (view !== 'map2d') { const m2 = await shotMean(); out.push({ name: `${label} 解除で画面の色が戻る（中央の平均色が元に一致）`, ok: dist(m2, m0) < 6, info: JSON.stringify({ before: m0, restored: m2 }) }); }
    // 1 件 → フライ・トゥ＋カード
    const cam0 = await p.evaluate(() => { const s = plot._fullLayout.scene; return s ? JSON.stringify(s._scene.getCamera().eye) : JSON.stringify(plot._fullLayout.xaxis.range); });
    const one = await lib.searchAndFocus(p, device, AWARD);
    const fc = await p.evaluate(() => {
      const card = document.getElementById('ka-card'), ring = document.getElementById('ka-ring');
      const s = plot._fullLayout.scene; const hd = card.querySelector('div[style*="font-weight:600"]');
      const g = plot._dbgView ? plot._dbgView().sel : null;
      return { card: card.style.display !== 'none', ring: ring && ring.style.display !== 'none',
               cam: s ? JSON.stringify(s._scene.getCamera().eye) : JSON.stringify(plot._fullLayout.xaxis.range),
               border: card.style.borderColor, header: hd ? hd.style.backgroundColor : null, pointColor: g != null ? colorOf[g] : null,
               award: g != null && getRow(g) ? getRow(g)[0] : null };
    });
    const norm = (v) => String(v).replace(/\s/g, '');
    const moved = fc.cam !== cam0;
    if (device === 'phone') out.push({ name: `${label} 1 件→フライ・トゥ＋カード（カメラ移動）`, ok: one && fc.card && fc.ring && moved && fc.award === AWARD, info: `card=${fc.card} moved=${moved} award=${fc.award}` });
    else out.push({ name: `${label} 1 件→カード（縁・見出し＝点の色）`, ok: one && fc.card && fc.pointColor && norm(fc.border) === norm(fc.pointColor) && norm(fc.header) === norm(fc.pointColor) && fc.award === AWARD, info: `border=${fc.border} point=${fc.pointColor}` });
    if (device === 'pc') {
      // 検索中のなげなわは該当だけを数え、見出しに検索語が付く。解除すると全件に戻る
      await p.keyboard.press('Escape'); await lib.sleep(300);
      await p.click('#ka-q'); await p.type('#ka-q', Q); await p.keyboard.press('Enter'); await lib.sleep(1200);
      await p.evaluate(() => Plotly.relayout(plot, { 'xaxis.range': [-8.64, 15.23], 'yaxis.range': [-1.1, 15.25] })); await lib.sleep(1200);
      const btn = await p.$('.modebar-btn[data-title="囲って集計（なげなわ）"]'); await btn.click(); await lib.sleep(200);
      await p.mouse.move(300, 200); await p.mouse.down(); for (const [x, y] of [[1200, 200], [1200, 800], [300, 800], [300, 200]]) await p.mouse.move(x, y, { steps: 4 }); await p.mouse.up(); await lib.sleep(800);
      const panelText = () => p.evaluate(() => { let t = ''; document.querySelectorAll('div').forEach((x) => { if (x.style.position === 'fixed' && x.style.bottom === '14px') t = x.textContent; }); return t; });
      const t1 = await panelText(); const hits = await p.evaluate(() => plot._dbgSearch().hits);
      out.push({ name: 'PC 2D 検索中のなげなわは該当だけ数える', ok: t1.indexOf(`選択: ${String(hits).replace(/\B(?=(\d{3})+(?!\d))/g, ',')}件`) === 0 && t1.indexOf(`（検索「${Q}」に該当）`) > 0, info: t1.slice(0, 50) });
      // タップ判定: 該当点の近く（灰色の点の方が近い位置）でも該当点を返す
      const tap = await p.evaluate(() => {
        let g = 0; while (!searchMask[g]) g++;
        const xy = projected(g); const rect = plot.getBoundingClientRect();
        const near = nearestGid(rect.left + xy[0] + 6, rect.top + xy[1] + 6);
        let nearAny = null; { const m = searchMask; searchMask = null; nearAny = nearestGid(rect.left + xy[0] + 6, rect.top + xy[1] + 6); searchMask = m; }
        return { g, near, hitNear: !!searchMask[near], nearAny, anyIsHit: !!searchMask[nearAny] };
      });
      out.push({ name: 'PC 2D 検索中のタップ判定は該当点を優先', ok: tap.hitNear, info: JSON.stringify(tap) });
      // 大区分を 1 つ隠すと重ね描きもその分だけ減る（可視状態の変化で描き直す）
      const before = await p.evaluate(() => plot._dbgSearch().overlayN);
      await p.evaluate(() => { const idx = M.traces.map((t, j) => (t.k === 'd' && t.dai === 'B') ? j : -1).filter((j) => j >= 0); return Plotly.restyle(plot, { visible: 'legendonly' }, idx); }); await lib.sleep(1500);
      const after = await p.evaluate(() => { const d = plot._dbgSearch(); return { n: d.overlayN, hits: d.hits, nonStillDim: (() => { let g = 0; while (searchMask[g]) g++; return plot._dbgPointColor(g) === '205,204,197,77'; })() }; });
      out.push({ name: 'PC 2D 大区分を隠すと強調と件数が減り、灰色は保たれる', ok: after.n < before && after.n === after.hits && after.nonStillDim, info: JSON.stringify({ before, after }) });
      await p.evaluate(() => { const idx = M.traces.map((t, j) => (t.k === 'd' && t.dai === 'B') ? j : -1).filter((j) => j >= 0); return Plotly.restyle(plot, { visible: true }, idx); }); await lib.sleep(1500);
      await p.click('#ka-q-clear'); await lib.sleep(1200);
      const t2 = await panelText();
      out.push({ name: 'PC 2D 解除でなげなわの集計が全件に戻る', ok: t2.indexOf('選択: ') === 0 && t2.indexOf('検索「') < 0 && parseInt(t2.replace(/[^0-9]/g, '').slice(0, 7), 10) > hits, info: t2.slice(0, 30) });
    }
    out.push({ name: `${label} ページエラーなし`, ok: p._errors.length === 0, info: p._errors[0] || '' });
    await p.close();
  }
  // PC 3D の検索中: 強調の円の縁（gl の点の真上でない所）にマウスを置いても吹き出しが出て、クリックでその課題のカード。該当から離れた所では出ない
  {
    const p = await lib.open(browser, url('/map3d/'), 'pc'); await lib.ready(p); await lib.sleep(800);
    await p.click('#ka-q'); await p.type('#ka-q', Q); await p.keyboard.press('Enter'); await lib.sleep(2500);
    const pts = await p.evaluate(() => {
      const P = proj3dSetup(); const hits = []; for (let g = 0; g < M.n; g++) if (searchMask[g]) { const xy = project3d(g, P); if (xy && xy[1] > 120) hits.push([g, xy[0], xy[1]]); }
      // 他の該当から 30px 以上離れた該当点（円の縁を狙えるように）
      let h = null; for (const a of hits) { let ok = true; for (const b of hits) { if (a !== b && Math.hypot(a[1] - b[1], a[2] - b[2]) < 30) { ok = false; break; } } if (ok) { h = a; break; } }
      let grey = null; for (let g = 0; g < M.n && !grey; g += 3) { if (searchMask[g]) continue; const xy = project3d(g, P); if (!xy || xy[1] < 120) continue; let dmin = 1e9; for (const b of hits) dmin = Math.min(dmin, Math.hypot(b[1] - xy[0], b[2] - xy[1])); if (dmin > 40) grey = { x: xy[0], y: xy[1] }; }
      return { hit: h && { g: h[0], x: h[1], y: h[2], award: getRow(h[0]) && getRow(h[0])[0] }, grey, r: plot._dbgSearch().hlR * plot._dbgPointSize().scale };
    });
    if (pts.hit) await p.mouse.move(pts.hit.x + pts.r + 2, pts.hit.y); await lib.sleep(400);
    const tipA = await p.evaluate(() => ({ shown: tip.style.display !== 'none', text: tip.textContent.slice(0, 120), hovered: hoveredGid }));
    out.push({ name: 'PC 3D 検索中: 強調の円の縁にホバーで吹き出し（該当の課題）', ok: !!pts.hit && tipA.shown && tipA.hovered === pts.hit.g, info: JSON.stringify({ hit: pts.hit, tip: tipA }) });
    if (pts.hit) { await p.mouse.click(pts.hit.x + pts.r + 2, pts.hit.y); await lib.sleep(1200); }
    const cardA = await p.evaluate(() => ({ card: document.getElementById('ka-card').style.display, sel: plot._dbgView().sel }));
    out.push({ name: 'PC 3D 検索中: 円の縁のクリックでその課題のカード', ok: cardA.card === 'block' && cardA.sel === pts.hit.g, info: JSON.stringify(cardA) });
    await p.keyboard.press('Escape'); await lib.sleep(300);
    if (pts.grey) { await p.mouse.move(pts.grey.x, pts.grey.y); await lib.sleep(400); }
    const tipB = await p.evaluate(() => ({ shown: tip.style.display !== 'none' }));
    out.push({ name: 'PC 3D 検索中: 該当から離れた灰色の点では吹き出しが出ない', ok: !!pts.grey && !tipB.shown, info: JSON.stringify(pts.grey) });
    out.push({ name: 'PC 3D ページエラーなし', ok: p._errors.length === 0, info: p._errors[0] || '' });
    await p.close();
  }
  // ?q= で開く（英語版 2D）: 読み込み完了後に絞り込まれ、英語の件数表示
  const p = await lib.open(browser, url(`/en/map2d/?q=${encodeURIComponent(Q)}`), 'pc');
  await lib.ready(p); await lib.sleep(1500);
  const qp = await p.evaluate(() => Object.assign(plot._dbgSearch(), { input: document.getElementById('ka-q').value, count: document.getElementById('ka-q-count').textContent, clear: document.getElementById('ka-q-clear').style.display }));
  out.push({ name: 'en 2D ?q= で開くと絞り込み済み（英語の件数）', ok: qp.active && qp.hits > 100 && qp.input === Q && /matching$/.test(qp.count) && qp.clear === 'block' && p._errors.length === 0, info: JSON.stringify(qp) });
  // サイトメニューの 3D へのリンクで移っても同じ検索のまま（リンクがクリック時に ?q= を付ける）
  await Promise.all([p.waitForNavigation({ waitUntil: 'load' }), p.evaluate(() => document.querySelector('a[data-view="map3d"]').click())]);
  await lib.ready(p); await lib.sleep(2500);
  const mv = await p.evaluate(() => Object.assign(plot._dbgSearch(), { path: location.pathname, url: location.search, input: document.getElementById('ka-q').value }));
  out.push({ name: 'en 2D → 3D へ移っても検索が続く（URL の ?q= を引き継ぐ）', ok: /\/en\/map3d\/$/.test(mv.path) && mv.url === '?q=' + encodeURIComponent(Q) && mv.active && mv.hits > 100 && mv.input === Q && p._errors.length === 0, info: JSON.stringify(mv) });
  await p.close();
  return out;
};
