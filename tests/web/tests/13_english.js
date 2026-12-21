// 英語版（docs/en/）: UI 文言が英語で、データ・リンク・言語切替・入口ページの案内が正しいか（2026-12-03）
module.exports = async ({ browser, url, lib }) => {
  const out = [];
  const JP = /[぀-ヿ一-鿿]/;
  const AWARD = '23K28479';
  // 1) 英語の 2D: 文言・ラベル・地名・資産のパス・言語リンク
  let p = await lib.open(browser, url(`/en/map2d/?award=${AWARD}`), 'pc');
  await lib.ready(p); await lib.sleep(800);
  const st = await p.evaluate(() => {
    const txt = (id) => { const e = document.getElementById(id); return e ? e.textContent : ''; };
    const link = document.getElementById('ka-lang');
    return {
      lang: document.documentElement.lang, mlang: M.lang, title: M.title, sub: M.sub,
      // 「色の見方」の特徴語（日本語のキーワード）は意図した日本語なので除く
      bar: txt('ka-bar').replace(txt('ka-color-body'), ''), help: txt('ka-help-body'), load: txt('ka-load-msg') + txt('ka-p2-msg'),
      cats: M.cats.join('|'), labels: M.traces.map((t) => t.label).join('|'), dai: JSON.stringify(M.daiNames),
      pn: M.placenames.levels[0].places.map((q) => q.w.join(' ')).join('|'),
      alt: link && link.getAttribute('href'), altText: link && link.textContent,
      hreflang: Array.from(document.querySelectorAll('link[rel=alternate][hreflang]')).map((l) => l.getAttribute('hreflang')).join(','),
      card: !!(document.getElementById('ka-card') && document.getElementById('ka-card').style.display !== 'none'),
      kaken: (document.querySelector('#ka-card a[data-open]') || {}).href,
      n: M.n, colors: colorOf.length,
    };
  });
  out.push({ name: 'en 2D 読み込み（点・色・カード）', ok: st.n === lib.N && st.colors === st.n && st.card && p._errors.length === 0, info: `n=${st.n} errors=${p._errors.length}` });
  out.push({ name: 'en カードの KAKEN リンクは英語ページ', ok: st.kaken === `https://kaken.nii.ac.jp/en/grant/KAKENHI-PROJECT-${AWARD}/`, info: st.kaken });
  out.push({ name: 'en lang=en・題・副題', ok: st.lang === 'en' && st.mlang === 'en' && /Map 2D/.test(st.title) && new RegExp(`FY2019–${lib.FY_MAX}`).test(st.sub), info: `${st.title} / ${st.sub}` });
  out.push({ name: 'en ヘッダー・操作・読み込み表示に日本語なし', ok: !JP.test(st.bar) && !JP.test(st.help) && !JP.test(st.load), info: (st.bar + st.help + st.load).match(JP) ? 'JP found' : '' });
  out.push({ name: 'en 種目・大区分ラベルに日本語なし', ok: !JP.test(st.cats) && !JP.test(st.labels) && /Unclassified/.test(st.dai), info: st.cats.slice(0, 60) });
  out.push({ name: 'en 地名は英語名', ok: /[A-Za-z]/.test(st.pn) && !JP.test(st.pn), info: st.pn.slice(0, 60) });
  out.push({ name: 'en 言語切替リンク（?award= を引き継ぐ）', ok: st.alt === `../../map2d/?award=${AWARD}` && st.altText === 'JP', info: `${st.alt} ${st.altText}` });
  out.push({ name: 'en hreflang 3 本', ok: st.hreflang === 'ja,en,x-default', info: st.hreflang });
  // 言語リンクを押すと記憶され、日本語の同じ課題に着く
  await p.evaluate(() => { try { localStorage.removeItem('ka-lang'); } catch (_) {} });
  await Promise.all([p.waitForNavigation({ waitUntil: 'load' }), p.evaluate(() => document.getElementById('ka-lang').click())]);
  await lib.plotted(p);
  const back = await p.evaluate(() => ({ path: location.pathname, q: location.search, lang: document.documentElement.lang, pref: localStorage.getItem('ka-lang'), alt: document.getElementById('ka-lang') && document.getElementById('ka-lang').getAttribute('href') }));
  out.push({ name: '切替で日本語の同じ課題へ・選択を記憶', ok: /\/docs\/map2d\/$/.test(back.path) && back.q === `?award=${AWARD}` && back.lang === 'ja' && back.pref === 'ja' && back.alt === `../en/map2d/?award=${AWARD}`, info: JSON.stringify(back) });
  await p.evaluate(() => { try { localStorage.removeItem('ka-lang'); } catch (_) {} });
  await p.close();
  // 2) 英語の 3D・球面が開く
  for (const view of ['map3d', 'globe']) {
    p = await lib.open(browser, url(`/en/${view}/`), 'pc');
    await lib.ready(p); await lib.sleep(300);
    const r = await p.evaluate(() => { const txt = (id) => { const e = document.getElementById(id); return e ? e.textContent : ''; };
      return { n: M.n, lang: M.lang, bar: txt('ka-bar').replace(txt('ka-color-body'), '') }; });
    out.push({ name: `en ${view} 読み込み・日本語なし`, ok: r.n === lib.N && r.lang === 'en' && !JP.test(r.bar) && p._errors.length === 0, info: `errors=${p._errors.length}` });
    await p.close();
  }
  // 3) 入口ページ: JP / EN の切替、記憶した言語への移動、英語の入口（見出しは SVG）
  p = await lib.open(browser, url('/'), 'pc');
  await p.evaluate(() => { try { localStorage.removeItem('ka-lang'); } catch (_) {} });
  await p.reload({ waitUntil: 'load' });
  const idx = await p.evaluate(() => ({ lang: document.getElementById('lang').getAttribute('href'), text: document.querySelector('header .lang').textContent.trim(), hl: document.querySelectorAll('link[rel=alternate][hreflang]').length }));
  out.push({ name: '入口（ja）: JP / EN の切替・hreflang', ok: idx.lang === 'en/' && idx.text === 'JP / EN' && idx.hl === 3, info: JSON.stringify(idx) });
  await p.evaluate(() => localStorage.setItem('ka-lang', 'en'));
  await Promise.all([p.waitForNavigation({ waitUntil: 'load' }), p.reload()]);
  const en = await p.evaluate(() => ({ path: location.pathname, lang: document.documentElement.lang, back: document.getElementById('lang').getAttribute('href'), nav: Array.from(document.querySelectorAll('nav a')).map((a) => a.getAttribute('href')).join(','), hero: getComputedStyle(document.querySelector('.hero')).backgroundImage, h1: !!document.querySelector('h1 svg path') && document.querySelector('h1 svg').getBoundingClientRect().height > 20 }));
  out.push({ name: '入口（ja）: 記憶が en なら英語の入口へ・見出しは SVG', ok: /\/docs\/en\/$/.test(en.path) && en.lang === 'en' && en.back === '../' && en.nav === 'map2d/,map3d/,globe/' && /hero\.jpg/.test(en.hero) && en.h1, info: JSON.stringify(en) });
  await p.evaluate(() => { try { localStorage.removeItem('ka-lang'); } catch (_) {} });
  await p.close();
  return out;
};
