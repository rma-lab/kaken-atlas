"""会話の中の小さな地図（MCP Apps）の下地を作る。

  uv run python tools/build_backdrop.py   （KAKEN_ATLAS_DATA_DIR か Hugging Face のデータセットを読む）

全課題の 2D 座標を粗い格子に落とし、格子ごとの「内容の色の平均」と「件数」を 1 枚の小さな PNG（RGBA）にする。
色＝内容由来の連続色（地図サイトと同じ）、不透明度＝件数。画面側はこれを拡大して淡い地形として敷き、その上に
検索結果の点を描く。範囲（座標 → 0..1 の対応）は map_backdrop.json に書き、サーバが点の位置を同じ対応で渡す。
座標や色を更新したら作り直す（データセットの版と対で管理する）。
"""
import json
import struct
import zlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from kaken_atlas_mcp.store import REVISION, dataset_dir

OUT = Path(__file__).resolve().parents[1] / "src/kaken_atlas_mcp/data"
W = 256  # 格子の横の数。縦は座標の縦横比から決める
PAD = 0.03  # 範囲の外側の余白（幅に対する割合）

d = dataset_dir(["metadata/*"])
t = pq.read_table(sorted((d / "metadata").glob("*.parquet")), columns=["umap2d_x", "umap2d_y", "color_r", "color_g", "color_b"])
x = t.column("umap2d_x").to_numpy().astype(np.float64)
y = t.column("umap2d_y").to_numpy().astype(np.float64)
rgb = np.stack([t.column(c).to_numpy() for c in ("color_r", "color_g", "color_b")], axis=1).astype(np.float64)

x0, x1, y0, y1 = x.min(), x.max(), y.min(), y.max()
px, py = (x1 - x0) * PAD, (y1 - y0) * PAD
x0, x1, y0, y1 = x0 - px, x1 + px, y0 - py, y1 + py
H = int(round(W * (y1 - y0) / (x1 - x0)))

ix = np.clip(((x - x0) / (x1 - x0) * W).astype(int), 0, W - 1)
iy = np.clip(((y1 - y) / (y1 - y0) * H).astype(int), 0, H - 1)  # 画像は下向き、座標は上向き
cell = iy * W + ix
n = np.bincount(cell, minlength=W * H).astype(np.float64)
img = np.zeros((H * W, 4), dtype=np.float64)
for k in range(3):
    img[:, k] = np.bincount(cell, weights=rgb[:, k], minlength=W * H) / np.maximum(n, 1)
# 不透明度は件数の平方根（密な所が潰れず、まばらな所も見える）。上位 1% の格子で頭打ち
top = np.quantile(n[n > 0], 0.99)
img[:, 3] = np.clip(np.sqrt(n / top), 0, 1) * 255
rgba = np.round(img).astype(np.uint8).reshape(H, W, 4)


def png(a: np.ndarray) -> bytes:
    h, w, _ = a.shape
    raw = b"".join(b"\x00" + a[r].tobytes() for r in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


(OUT / "map_backdrop.png").write_bytes(png(rgba))
(OUT / "map_backdrop.json").write_text(json.dumps({
    "revision": REVISION, "n": int(len(x)), "w": W, "h": H,
    "x0": round(float(x0), 5), "x1": round(float(x1), 5), "y0": round(float(y0), 5), "y1": round(float(y1), 5),
}))
print(W, H, (OUT / "map_backdrop.png").stat().st_size, "bytes", "empty cells", float((n == 0).mean()).__round__(3))
