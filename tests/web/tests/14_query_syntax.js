// 検索語の書き方（2026-12-12）: 空白で AND、OR / | で OR、-語 で除外、"…" で句、/…/ で正規表現、NFKC＋小文字で比較。
// 不正な正規表現は「式が不正」を出して絞り込みを解除。英語版は「Invalid pattern」。件数は runSearch 直後に同期で読める。
module.exports = async ({ browser, url, lib }) => {
  const out = [];
  const p = await lib.open(browser, url('/map2d/'), 'pc');
  await lib.ready(p); await lib.sleep(800);
  const hits = async (q) => p.evaluate((q) => { const t0 = performance.now(); runSearch(q); return { n: plot._dbgSearch().hits, ms: Math.round(performance.now() - t0), count: document.getElementById('ka-q-count').textContent, active: plot._dbgSearch().active, text: searchText }; }, q);
  const a = await hits('量子'), b = await hits('暗号'), ab = await hits('量子 暗号'), aOrB = await hits('量子 OR 暗号'), aBar = await hits('量子|暗号'), aNotB = await hits('量子 -暗号');
  out.push({ name: '空白は AND（単語より少なく、0 より多い）', ok: ab.n > 0 && ab.n < a.n && ab.n < b.n, info: JSON.stringify({ a: a.n, b: b.n, ab: ab.n }) });
  out.push({ name: 'OR は和集合（a + b − a∧b）', ok: aOrB.n === a.n + b.n - ab.n && aBar.n === aOrB.n, info: JSON.stringify({ or: aOrB.n, bar: aBar.n, expect: a.n + b.n - ab.n }) });
  out.push({ name: '-語 は除外（a − a∧b）', ok: aNotB.n === a.n - ab.n, info: JSON.stringify({ not: aNotB.n, expect: a.n - ab.n }) });
  const mixed = await hits('量子 暗号 OR 通信'), c = await hits('通信'), ac = await hits('量子 通信'), abc = await hits('量子 暗号 通信');
  out.push({ name: 'OR は AND より強く結ぶ（a (b OR c) = a∧b + a∧c − a∧b∧c）', ok: mixed.n === ab.n + ac.n - abc.n, info: JSON.stringify({ mixed: mixed.n, expect: ab.n + ac.n - abc.n }) });
  const ph = await hits('"量子 暗号"'), ph2 = await hits('量子暗号');
  out.push({ name: '"…" は句（空白を含めて一致。AND より少ない）', ok: ph.n < ab.n && ph2.n >= 0, info: JSON.stringify({ phrase: ph.n, and: ab.n }) });
  const re = await hits('/量子(暗号|通信)/'), re2 = await hits('量子暗号 OR 量子通信');
  out.push({ name: '/…/ は正規表現（OR と同じ結果）', ok: re.n > 0 && re.n === re2.n, info: JSON.stringify({ re: re.n, or: re2.n }) });
  const bad = await hits('/量子(/');
  out.push({ name: '不正な正規表現は「式が不正」を出して解除', ok: !bad.active && bad.count === '式が不正', info: JSON.stringify(bad) });
  const w1 = await hits('ＡＩ'), w2 = await hits('ai'), w3 = await hits('AI');
  out.push({ name: '全角・大文字小文字を同一視（ＡＩ = ai = AI）', ok: w1.n > 0 && w1.n === w2.n && w2.n === w3.n, info: JSON.stringify({ zen: w1.n, lower: w2.n, upper: w3.n }) });
  const ex = await hits('量子 -暗号 OR 通信');  // 除外付きの OR: (¬暗号 ∨ 通信)
  out.push({ name: '除外は OR の項にも付く（a (¬b ∨ c)）', ok: ex.n === a.n - ab.n + abc.n, info: JSON.stringify({ got: ex.n, expect: a.n - ab.n + abc.n }) });
  out.push({ name: '解析込みの検索時間が 400ms 未満（正規表現）', ok: re.ms < 400 && ab.ms < 400, info: `re=${re.ms}ms and=${ab.ms}ms` });
  // なげなわ・URL は入力した表記のまま（searchText）
  const raw = await hits('量子  OR  暗号');
  out.push({ name: '入力した表記をそのまま保持（URL と集計の見出し用）', ok: raw.text === '量子  OR  暗号' && decodeURIComponent(await p.evaluate(() => location.search)) === '?q=量子  OR  暗号', info: raw.text });
  out.push({ name: 'コンソールにエラーなし', ok: p._errors.length === 0, info: JSON.stringify(p._errors.slice(0, 2)) });
  await p.close();
  // 英語版: 不正な式の文言
  const pe = await lib.open(browser, url('/en/map2d/'), 'pc');
  await lib.ready(pe); await lib.sleep(800);
  const be = await pe.evaluate(() => { runSearch('/(/'); return document.getElementById('ka-q-count').textContent; });
  out.push({ name: 'en 不正な式は「Invalid pattern」', ok: be === 'Invalid pattern', info: be });
  await pe.close();
  return out;
};
