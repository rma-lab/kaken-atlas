// 旧版 docs/v1/（v1.18、2025 年度まで。2026-12-21）: 新版の Service Worker が動いている状態で旧版が開き、札から新版の同じビューへ行ける。
// 旧版は自分の Service Worker を登録しない（新版のものと ka-* キャッシュを消し合うため）。検索エンジンには載せない。
module.exports = async ({ browser, url, lib }) => {
  const out = [], N1 = 206078;
  // 先に新版を開いて Service Worker を有効にする
  let p = await lib.open(browser, url('/map2d/'), 'pc');
  await lib.ready(p);
  await p.evaluate(() => navigator.serviceWorker.ready);
  await p.close();
  for (const [label, path, back] of [['v1 2D', '/v1/map2d/', '/map2d/'], ['v1 3D', '/v1/map3d/', '/map3d/'], ['v1 球面', '/v1/globe/', '/globe/'], ['v1 en 2D', '/v1/en/map2d/', '/en/map2d/']]) {
    p = await lib.open(browser, url(path), 'pc');
    await lib.ready(p); await lib.sleep(500);
    const r = await p.evaluate(async () => {
      const b = document.getElementById('ka-legacy'), bar = document.getElementById('ka-q').getBoundingClientRect(), br = b && b.getBoundingClientRect();
      const regs = await navigator.serviceWorker.getRegistrations();
      return { n: M.n, fy: M.fy, rows: !!getRow(0) && !!getRow(M.n - 1), badge: b && b.textContent, href: b && b.href, clear: !!br && br.top >= bar.bottom, visible: !!br && br.width > 0 && br.left >= 0,
        robots: (document.querySelector('meta[name=robots]') || {}).content, scopes: regs.map((x) => new URL(x.scope).pathname.replace(/^\/docs/, '')).join(',') };
    });
    out.push({ name: `${label} 旧版のデータで開く（206,078 件・2025 年度まで）`, ok: r.n === N1 && r.fy[1] === 2025 && r.rows && p._errors.length === 0, info: `n=${r.n} fy=${r.fy} errors=${p._errors.join('/').slice(0, 120)}` });
    out.push({ name: `${label} 旧版の札が検索欄に重ならず、新版の同じビューを指す`, ok: r.visible && r.clear && /v1/.test(r.badge) && r.href === url(back), info: `${r.badge} → ${r.href}` });
    out.push({ name: `${label} noindex・自分の Service Worker を持たない`, ok: r.robots === 'noindex' && r.scopes === '/', info: `robots=${r.robots} scopes=${r.scopes}` });
    await p.close();
  }
  // 入口: 新版の脚注から旧版へ、旧版の札から新版へ
  p = await lib.open(browser, url('/'), 'pc');
  const a = await p.evaluate(() => { const l = document.querySelector('footer a[href="v1/"]'); return l && l.href; });
  out.push({ name: '入口の脚注に旧版へのリンク', ok: a === url('/v1/'), info: String(a) });
  await p.goto(url('/v1/'), { waitUntil: 'load' });
  const v = await p.evaluate(() => ({ badge: document.getElementById('ka-legacy').href, lead: document.querySelector('.lead').textContent, nav: Array.from(document.querySelectorAll('nav a')).map((x) => x.getAttribute('href')).join(',') }));
  out.push({ name: '旧版の入口: 札が新版の入口を指し、3 ビューは旧版の中を指す', ok: v.badge === url('/') && /206,078/.test(v.lead) && v.nav === 'map2d/,map3d/,globe/', info: JSON.stringify(v) });
  await p.close();
  p = await lib.open(browser, url('/en/'), 'pc');
  const e = await p.evaluate(() => { const l = document.querySelector('footer a[href="../v1/en/"]'); return l && l.href; });
  out.push({ name: '英語の入口の脚注に旧版へのリンク', ok: e === url('/v1/en/'), info: String(e) });
  await p.close();
  return out;
};
