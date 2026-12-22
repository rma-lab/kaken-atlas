// 課題を選んだあと、周辺の課題も見比べられる（2026-12-22）。PC のみ（タッチにホバーはない）。
// ・選んだあとカーソルを動かし始めると、カードはふわっと消えて黒丸だけが残る。ほかの点には小窓が出る
// ・カードへまっすぐ向かえば消える前に乗れる（カードの上では消えない）
// ・黒丸に戻るとカードが戻る。黒丸の上では、重なった別の点の小窓を出さない
// ・クリックで小窓がカードに変わるとき、枠の左上と幅が変わらない
module.exports = async ({ browser, url, lib }) => {
  const out = [], AWARD = '23K28479';
  for (const [label, view] of [['PC 2D', 'map2d'], ['PC 3D', 'map3d'], ['PC globe', 'globe']]) {
    const p = await lib.open(browser, url(`/${view}/?award=${AWARD}`), 'pc');
    await lib.ready(p); await lib.sleep(view === 'map2d' ? 1500 : 3500);
    const st = () => p.evaluate(() => {
      const c = document.getElementById('ka-card'), t = document.getElementById('ka-tip'), r = c.getBoundingClientRect(), g = document.getElementById('ka-ring');
      return { sel: selGid, h: hoveredGid, card: c.style.display !== 'none', op: +getComputedStyle(c).opacity, tip: t.style.display !== 'none',
               ring: !!g && g.style.display !== 'none', cl: r.left, ct: r.top, text: t.textContent.slice(0, 40) };
    });
    const s0 = await st();
    // カードや操作部品に隠れていない、選択中でない点を画面上で探す
    const cand = await p.evaluate(() => {
      const pr = plot.getBoundingClientRect(), cr = document.getElementById('ka-card').getBoundingClientRect(), res = [];
      const sp = is3d ? project3d(selGid) : projected(selGid);
      for (let g = 0; g < M.n && res.length < 400; g += 37) {
        if (g === selGid) continue;
        const xy = is3d ? project3d(g) : projected(g); if (!xy) continue;
        const x = xy[0], y = xy[1];
        if (x < pr.left + 60 || x > pr.right - 400 || y < pr.top + 80 || y > pr.bottom - 340) continue;
        if (x > cr.left - 20 && x < cr.right + 20 && y > cr.top - 20 && y < cr.bottom + 20) continue;
        if (Math.hypot(x - sp[0], y - sp[1]) < 60) continue;
        res.push([x, y]);
      }
      return { pts: res, sp };
    });
    const [sx, sy] = cand.sp;
    // カードへまっすぐ向かう: 消えない
    await p.mouse.move(sx - 1, sy); await p.mouse.move(sx, sy); await lib.sleep(200);
    await p.mouse.move(s0.cl + 60, s0.ct + 24, { steps: 4 }); await lib.sleep(500);
    const onCard = await st();
    out.push({ name: `${label} カードへまっすぐ向かえば消えずに乗れる`, ok: s0.card && onCard.card && onCard.op === 1, info: JSON.stringify({ card: onCard.card, op: onCard.op }) });
    // 離れる: ふわっと消えて黒丸だけ。ほかの点には小窓
    await p.mouse.move(sx, sy, { steps: 3 }); await lib.sleep(300);
    await p.mouse.move(sx - 90, sy - 70, { steps: 6 }); await lib.sleep(90);
    const mid = await st(); await lib.sleep(450); const gone = await st();
    out.push({ name: `${label} カーソルを動かし始めるとカードがふわっと消え、黒丸だけ残る`, ok: mid.card && mid.op > 0 && mid.op < 1 && !gone.card && gone.ring && gone.sel === s0.sel, info: JSON.stringify({ mid: mid.op, gone: gone.card, ring: gone.ring }) });
    let hit = null;
    for (const [x, y] of cand.pts) {
      await p.mouse.move(x - 3, y - 3); await p.mouse.move(x, y); await lib.sleep(120);
      const h = await st();
      if (h.tip && h.h !== null && h.h !== h.sel) { hit = Object.assign(h, { x, y }); break; }
    }
    out.push({ name: `${label} 選んだまま、ほかの点にホバーすると小窓が出る`, ok: !!hit && !hit.card && hit.ring && hit.sel === s0.sel && hit.text.length > 5, info: JSON.stringify(hit || { tried: cand.pts.length }).slice(0, 220) });
    // 黒丸に戻る（中心と、少し外した位置）: カードが戻り、小窓は出ない
    const backs = [];
    for (const [ox, oy] of [[0, 0], [5, 3], [-6, 4]]) {
      await p.mouse.move(sx - 90, sy - 70, { steps: 6 }); await lib.sleep(450);
      await p.mouse.move(sx + ox - 12, sy + oy, { steps: 3 }); await p.mouse.move(sx + ox, sy + oy, { steps: 3 }); await lib.sleep(500);
      const b = await st(); backs.push(b.card && b.op === 1 && !b.tip);
    }
    out.push({ name: `${label} 黒丸に戻るとカードが戻り、小窓は出ない`, ok: backs.every(Boolean), info: JSON.stringify(backs) });
    // 消えかけの途中で黒丸に戻ると、その場でくっきり戻る
    await p.mouse.move(sx - 45, sy, { steps: 2 }); await lib.sleep(60); await p.mouse.move(sx, sy, { steps: 2 }); await lib.sleep(450);
    const b2 = await st();
    out.push({ name: `${label} 消えかけの途中で黒丸に戻ると元に戻る`, ok: b2.card && b2.op === 1, info: JSON.stringify({ card: b2.card, op: b2.op }) });
    // ほかの点をクリックすると選択がその課題へ移り、カードが出る。枠の左上と幅は小窓と同じ（その場で下へ伸びるだけ）
    {
      let tb = null, q = null;
      for (const c of cand.pts.slice(3)) {
        await p.mouse.move(c[0] - 3, c[1] - 3); await p.mouse.move(c[0] + 2, c[1] + 2); await lib.sleep(150);  // 点の中心から少しずらす
        tb = await p.evaluate(() => { const t = document.getElementById('ka-tip'), r = t.getBoundingClientRect(); return { on: t.style.display !== 'none', l: r.left, t: r.top, w: r.width }; });
        if (tb.on) { q = c; break; }
      }
      if (q) {
        await p.mouse.click(q[0] + 2, q[1] + 2); await lib.sleep(1200);
        const cb = await p.evaluate(() => { const c = document.getElementById('ka-card'), r = c.getBoundingClientRect(); return { sel: selGid, on: c.style.display !== 'none', tip: document.getElementById('ka-tip').style.display !== 'none', l: r.left, t: r.top, w: r.width }; });
        out.push({ name: `${label} ほかの点をクリックするとカードがその課題へ移る`, ok: cb.on && cb.sel !== null && cb.sel !== s0.sel && !cb.tip, info: JSON.stringify({ sel: cb.sel, on: cb.on, tip: cb.tip }) });
        out.push({ name: `${label} クリックで小窓がカードに変わっても左上と幅が同じ`, ok: cb.on && Math.abs(cb.l - tb.l) <= 1 && Math.abs(cb.t - tb.t) <= 1 && Math.abs(cb.w - tb.w) < 1, info: JSON.stringify({ tb, cb }) });
      } else out.push({ name: `${label} ほかの点をクリックするとカードがその課題へ移る`, ok: false, info: '小窓を出せる点が見つからない' });
    }
    out.push({ name: `${label} コンソールにエラーなし`, ok: p._errors.length === 0, info: p._errors.join(' / ').slice(0, 160) });
    await p.close();
  }
  return out;
};
