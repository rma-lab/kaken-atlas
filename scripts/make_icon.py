"""地図サイトのアイコン（favicon / PWA / apple-touch-icon）を生成する。

デザイン（2026-12-10 決定、羅針盤から変更）：淡いグラデーションの地（左上 薄紫 → 右下 薄青）に「星座」。
課題＝点（内容色の環から 5 色）、近さ＝線（淡い青藍）。地図の中身は点群なので点を主役にし、
地図・羅針盤のような直接的な図像は使わない。地名・区分より先にある「点と近さ」の構造を表す。

    uv run scripts/make_icon.py            # docs/ に書き出し
    uv run scripts/make_icon.py --out DIR  # 確認用

出力：icon-512.png / icon-192.png / icon-maskable-512.png（星座を小さめに＝Android の中央80%円安全域）/
      apple-touch-icon.png（180px、不透明）/ favicon.png（64px、角丸透過）

没案（2026-09-06〜12-10）: 羅針盤（大区分色相環＋針。「アトラスとコンパスでは直接的すぎる」）、等高線（的に見える）、
点群の島（16px で靄）、開いた環、重なる面、文字 K。濃色・単色・グラデの背景は試作の上、淡いグラデに決定。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SS = 2048  # 超解像で描いて縮小

# 内容色の環（plot_map_dai.DAI_COLORS の A, D, J, G, H）から 5 色。点の順は P と対応
DOTS = ["#bf50a0", "#0088db", "#9b5fce", "#2e9932", "#ce5601"]
P = [(28, 64), (45, 35), (70, 28), (74, 58), (52, 78)]  # 100 単位の座標
EDGES = [(0, 1), (1, 2), (1, 3), (3, 4), (0, 4)]
DOT_R, LINE_W = 6.5, 2.4  # 100 単位
BG0, BG1 = "#f1e6f6", "#e2ecfa"  # 左上 → 右下
LINE = "#4f72d6"  # 線（藍より少し青く。ユーザ指定 2026-12-10）
LINE_ALPHA = 0.5


def hex2rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def gradient(size: int) -> Image.Image:
    a, b = np.array(hex2rgb(BG0), float), np.array(hex2rgb(BG1), float)
    yy, xx = np.mgrid[0:size, 0:size]
    t = ((xx + yy) / (2 * (size - 1)))[..., None]
    return Image.fromarray(np.clip(a * (1 - t) + b * t, 0, 255).astype(np.uint8))


def render(scale: float = 1.0) -> Image.Image:
    """scale<1 で星座を中心に縮める（maskable 用）。"""
    img = gradient(SS).convert("RGBA")
    c = SS / 2
    u = SS / 100 * scale  # 100 単位 → 画素
    pts = [(c + (x - 50) * u, c + (y - 50) * u) for x, y in P]
    lines = Image.new("RGBA", (SS, SS), (0, 0, 0, 0))
    ld = ImageDraw.Draw(lines)
    lr, lg, lb = hex2rgb(LINE)
    w = LINE_W * u
    for i, j in EDGES:
        ld.line([pts[i], pts[j]], fill=(lr, lg, lb, int(255 * LINE_ALPHA)), width=int(round(w)))
        for k in (i, j):  # 丸い線端
            x, y = pts[k]
            ld.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=(lr, lg, lb, int(255 * LINE_ALPHA)))
    img.alpha_composite(lines)
    d = ImageDraw.Draw(img)
    r = DOT_R * u
    for (x, y), col in zip(pts, DOTS):
        d.ellipse([x - r, y - r, x + r, y + r], fill=hex2rgb(col) + (255,))
    return img.convert("RGB")


def rounded(img: Image.Image, size: int, radius_ratio: float = 0.2) -> Image.Image:
    im = img.resize((size, size), Image.LANCZOS).convert("RGBA")
    m = Image.new("L", (size, size), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, size - 1, size - 1], radius=int(size * radius_ratio), fill=255)
    im.putalpha(m)
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "docs")
    ap.add_argument("--line", default=None, help="線の色（確認用に上書き）")
    args = ap.parse_args()
    if args.line:
        global LINE
        LINE = args.line
    args.out.mkdir(parents=True, exist_ok=True)

    img = render()
    img.resize((512, 512), Image.LANCZOS).save(args.out / "icon-512.png", optimize=True)
    img.resize((192, 192), Image.LANCZOS).save(args.out / "icon-192.png", optimize=True)
    img.resize((180, 180), Image.LANCZOS).save(args.out / "apple-touch-icon.png", optimize=True)
    rounded(img, 64).save(args.out / "favicon.png", optimize=True)
    render(scale=0.82).resize((512, 512), Image.LANCZOS).save(args.out / "icon-maskable-512.png", optimize=True)
    print(f"出力: {args.out}/icon-512.png, icon-192.png, icon-maskable-512.png, apple-touch-icon.png, favicon.png")


if __name__ == "__main__":
    main()
