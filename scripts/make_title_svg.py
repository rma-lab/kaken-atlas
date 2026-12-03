"""英語の入口ページの見出し「科研費 学術地図」を文字の輪郭（SVG のパス）にして docs/en/index.html に埋め込む。

日本語フォントのない環境（英語圏の Linux など）でも豆腐にならないよう、ヒラギノ角ゴシック W6 の輪郭を焼き込む
（文字はパスなので選択・検索はできない。見出しの文字列は aria-label と隠しテキストで残す）。2026-12-03。

使い方: uv run python scripts/make_title_svg.py   # docs/en/index.html の <!-- title-svg --> … <!-- /title-svg --> を置き換える
"""

from __future__ import annotations

import re
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTCollection

FONT = Path("/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc")
FACE = "Hiragino Sans W6"
TEXT = "科研費 学術地図"
HTML = Path("docs/en/index.html")
SPACE_SCALE = 0.55  # 全角スペースほど空けない


def main() -> None:
    font = next(f for f in TTCollection(str(FONT)).fonts if f["name"].getDebugName(4) == FACE)
    cmap, glyphs, hmtx = font.getBestCmap(), font.getGlyphSet(), font["hmtx"]
    upm = font["head"].unitsPerEm
    asc, desc = font["OS/2"].sTypoAscender, font["OS/2"].sTypoDescender
    x, paths = 0, []
    for ch in TEXT:
        name = cmap[ord(ch)]
        adv = hmtx[name][0]
        if ch == " ":
            x += int(adv * SPACE_SCALE)
            continue
        pen = SVGPathPen(glyphs)
        glyphs[name].draw(TransformPen(pen, (1, 0, 0, -1, x, 0)))  # y を上向きに
        paths.append(pen.getCommands())
        x += adv
    w, h = x, asc - desc
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 {-asc} {w} {h}" role="img" aria-label="{TEXT}">'
           f'<title>{TEXT}</title><path fill="currentColor" d="{" ".join(paths)}"/></svg>')
    html = HTML.read_text(encoding="utf-8")
    new, n = re.subn(r"(<!-- title-svg -->)[\s\S]*?(<!-- /title-svg -->)", lambda m: m.group(1) + svg + m.group(2), html)
    assert n == 1, "docs/en/index.html に <!-- title-svg --> … <!-- /title-svg --> が要る"
    HTML.write_text(new, encoding="utf-8")
    print(f"{HTML}: 見出し SVG {len(svg) / 1e3:.1f} KB（{upm} upm、幅 {w}、高さ {h}）")


if __name__ == "__main__":
    main()
