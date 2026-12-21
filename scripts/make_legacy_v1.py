"""旧版サイト（v1.18、2019–2025 年度・206,078 件）を docs/v1/ に残す（2026-12-21、v2.0 の公開時に一度だけ実行）。

タグ v1.18 の docs/ を取り出して docs/v1/ に置き、旧版として配るための最小限の手直しをする:
  - Service Worker の登録を外す（新版の sw.js が /kaken-atlas/ 全体を見ており、旧版のデータもそのまま端末に保存される。
    旧版が自分の sw.js を持つと、互いの ka-* キャッシュを消し合う）
  - 検索エンジンに載せない（noindex。canonical は元から新版の同じページを指している）。hreflang の alternate は外す
  - 画面の左上に「旧版 v1（2025年度まで）・最新版へ」の札を出す（リンク先は新版の同じビュー）

使い方:
    uv run python scripts/make_legacy_v1.py     # docs/v1/ が既にあれば止まる
"""

from __future__ import annotations

import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAG = "v1.18"
OUT = ROOT / "docs/v1"
SKIP = {"sw.js", "sitemap.xml", "robots.txt", "llms.txt", "ogp.png"}  # 新版のものを使う・旧版には要らない

SW_RE = re.compile(r"window\.addEventListener\('load', function \(\) \{ navigator\.serviceWorker\.register\('[^']*'\)\.catch\(function \(\) \{\}\); \}\);")
ALT_RE = re.compile(r'<link rel="alternate" hreflang="[^"]*" href="[^"]*">\n?')
STYLE = (
    "<style>#ka-legacy{z-index:30;padding:5px 11px;border-radius:999px;background:rgba(255,255,255,.92);border:1px solid #d9d7cf;"
    "box-shadow:0 1px 4px rgba(0,0,0,.08);color:#3a3a36;font:12px/1.4 -apple-system,BlinkMacSystemFont,'Hiragino Sans','Noto Sans JP',sans-serif;"
    "text-decoration:none;white-space:nowrap}#ka-legacy span{color:#4f72d6}"
    # 地図: 検索欄の下の左上。スマホはその段に操作アイコンが並ぶので一段下げる
    "#ka-legacy.view{position:fixed;left:12px;top:56px}@media (max-width:640px){#ka-legacy.view{top:112px}}"
    # 入口: 見出しの文の下に置く
    "#ka-legacy.top{display:inline-block;margin-top:14px;position:relative}</style>\n"
)
BADGE = '<a id="ka-legacy" class="{cls}" href="{href}">{text} <span>{go}</span></a>\n'


def patch(path: Path, rel: str) -> None:
    """rel は docs/v1/ からの相対パス（例 "en/map2d/index.html"）。"""
    s = path.read_text(encoding="utf-8")
    n_sw = len(SW_RE.findall(s))
    assert n_sw == 1, f"{rel}: Service Worker の登録が {n_sw} か所"
    s = SW_RE.sub("/* 旧版: Service Worker は登録しない（新版のものが兼ねる） */", s)
    s = ALT_RE.sub("", s)
    assert '<meta name="robots"' not in s
    s = s.replace("<head>", '<head>\n<meta name="robots" content="noindex">', 1)
    parts = rel.split("/")[:-1]                      # [] / ["en"] / ["map2d"] / ["en","map2d"]
    en = bool(parts) and parts[0] == "en"
    href = "../" * (len(parts) + 1) + "/".join(parts) + ("/" if parts else "")
    is_view = parts[-1:] and parts[-1] in ("map2d", "map3d", "globe")
    badge = BADGE.format(
        cls="view" if is_view else "top", href=href,
        text="Old version v1 (through FY2025)" if en else "旧版 v1（2025年度まで）",
        go="Latest version →" if en else "最新版へ →",
    )
    s = s.replace("</head>", STYLE + "</head>", 1)
    if is_view:
        assert s.count("</body>") == 1, rel
        s = s.replace("</body>", badge + "</body>")
    else:  # 入口ページ: <p class="lead">…</p> の直後
        m = re.search(r'<p class="lead">.*?</p>\n', s, re.S)
        assert m, rel
        s = s[:m.end()] + "  " + badge + s[m.end():]
    path.write_text(s, encoding="utf-8")
    print(f"  {rel}: 札のリンク先 {href}")


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} が既にある（作り直すなら先に消す）")
    with tempfile.TemporaryDirectory() as tmp:
        tar = Path(tmp) / "docs.tar"
        subprocess.run(["git", "-C", str(ROOT), "archive", "-o", str(tar), TAG, "docs"], check=True)
        with tarfile.open(tar) as t:
            t.extractall(tmp, filter="data")
        src = Path(tmp) / "docs"
        for name in SKIP:
            (src / name).unlink(missing_ok=True)
        src.rename(OUT) if src.stat().st_dev == OUT.parent.stat().st_dev else __import__("shutil").move(str(src), str(OUT))
    pages = sorted(OUT.rglob("index.html"))
    assert len(pages) == 8, [str(p) for p in pages]
    for p in pages:
        patch(p, p.relative_to(OUT).as_posix())
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"出力: {OUT}（{TAG} の docs/、{len(pages)} ページ、{size / 1e6:.0f} MB）")


if __name__ == "__main__":
    main()
