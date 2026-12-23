"""問い合わせ文の埋め込みと全数探索の実測（MCP サーバの設計用、2026-12-23）。

使い方:
  uv run --no-sync python scripts/bench_query_embed.py latency --device cpu --threads 2
  uv run --no-sync python scripts/bench_query_embed.py latency --device mps
  uv run --no-sync python scripts/bench_query_embed.py knn --threads 2
  uv run --no-sync python scripts/bench_query_embed.py prefix --device mps --n 500

latency: Ruri v3 310m の読み込み時間・短文と長文の埋め込み時間・常駐メモリ。設定ごとに別プロセスで実行する。
knn:     235,398 × 768 の全数探索（行列・ベクトル積と上位 k 件の取り出し）。
prefix:  問い合わせの接頭辞の比較。題名だけ／キーワードだけを問い合わせにして、その課題自身（題名＋キーワード＋概要を
         空の接頭辞で埋め込んだベクトル）が何位に来るかを見る。正解のある代理評価で、検索品質そのものではない。
"""
from __future__ import annotations

import argparse
import os
import resource
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = "cl-nagoya/ruri-v3-310m"
SHORT = "量子コンピュータの誤り訂正"


def rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024


def load_matrix():
    import numpy as np
    import polars as pl

    df = pl.read_parquet(ROOT / "data/processed/embeddings.parquet")
    return np.ascontiguousarray(np.stack(df["embedding"].to_numpy()).astype(np.float32))


def long_text(target: int = 300) -> tuple[str, int]:
    import polars as pl

    t = pl.read_parquet(ROOT / "data/processed/corpus.parquet", columns=["text", "n_tokens"])
    row = t.with_columns((pl.col("n_tokens") - target).abs().alias("d")).sort("d").row(0, named=True)
    return row["text"], int(row["n_tokens"])


def cmd_latency(a):
    import torch

    if a.threads:
        torch.set_num_threads(a.threads)
    t0 = time.perf_counter()
    from sentence_transformers import SentenceTransformer

    t_import = time.perf_counter() - t0
    t0 = time.perf_counter()
    m = SentenceTransformer(MODEL, device=a.device)
    t_load = time.perf_counter() - t0
    rss_loaded = rss_mb()
    lt, n_long = long_text()
    out = {}
    for name, text in [("short", SHORT), ("long", lt)]:
        t0 = time.perf_counter()
        m.encode([text], normalize_embeddings=True)
        first = time.perf_counter() - t0
        ts = []
        for _ in range(a.repeat):
            t0 = time.perf_counter()
            m.encode([text], normalize_embeddings=True)
            ts.append(time.perf_counter() - t0)
        out[name] = (first, statistics.median(ts), min(ts), max(ts))
    n_short = len(m.tokenizer(SHORT)["input_ids"])
    print(f"device={a.device} threads={a.threads or 'default'} torch={torch.__version__}")
    print(f"  import {t_import:.1f}s  load {t_load:.1f}s  rss after load {rss_loaded:.0f} MB  peak rss {rss_mb():.0f} MB")
    for name, n in [("short", n_short), ("long", n_long)]:
        f, med, lo, hi = out[name]
        print(f"  {name} ({n} tokens): first {f*1000:.0f} ms, median {med*1000:.0f} ms (min {lo*1000:.0f}, max {hi*1000:.0f})")


def cmd_knn(a):
    import numpy as np

    t0 = time.perf_counter()
    X = load_matrix()
    t_read = time.perf_counter() - t0
    q = X[12345].copy()
    ts, ts_top = [], []
    for _ in range(a.repeat):
        t0 = time.perf_counter()
        s = X @ q
        t1 = time.perf_counter()
        idx = np.argpartition(-s, 50)[:50]
        idx = idx[np.argsort(-s[idx])]
        t2 = time.perf_counter()
        ts.append(t1 - t0)
        ts_top.append(t2 - t1)
    print(f"knn threads={os.environ.get('VECLIB_MAXIMUM_THREADS', 'default')} shape={X.shape}")
    print(f"  read parquet -> matrix {t_read:.1f}s  rss {rss_mb():.0f} MB")
    print(f"  matmul median {statistics.median(ts)*1000:.1f} ms, top-50 {statistics.median(ts_top)*1000:.1f} ms")
    # float16 にしたときの上位 10 件の重なり
    X16 = X.astype(np.float16)
    rng = np.random.default_rng(0)
    ov = []
    for i in rng.choice(len(X), 200, replace=False):
        a32 = np.argsort(-(X @ X[i]))[:11]
        a16 = np.argsort(-(X16.astype(np.float32) @ X[i]))[:11]
        ov.append(len(set(a32) & set(a16)) / 11)
    print(f"  float16 top-11 overlap with float32: mean {np.mean(ov):.4f}, min {np.min(ov):.3f}")


def cmd_prefix(a):
    import numpy as np
    import polars as pl
    from sentence_transformers import SentenceTransformer

    X = load_matrix()
    c = pl.read_parquet(ROOT / "data/processed/corpus.parquet", columns=["award_number", "title"])
    aw = pl.read_parquet(ROOT / "data/interim/awards.parquet", columns=["award_number", "keywords"])
    c = c.join(aw, on="award_number", how="left")
    titles = [t or "" for t in c["title"].to_list()]
    kws = [" ".join(k) if k else "" for k in c["keywords"].to_list()]
    rng = np.random.default_rng(42)
    ok = np.array([i for i in range(len(titles)) if titles[i] and kws[i]])
    pick = rng.choice(ok, a.n, replace=False)
    m = SentenceTransformer(MODEL, device=a.device)
    kinds = {"title": [titles[i] for i in pick], "keywords": [kws[i] for i in pick]}
    print(f"prefix comparison: n={a.n}, corpus={len(X)}")
    print(f"{'query':9s} {'prefix':12s} {'R@1':>6s} {'R@10':>6s} {'R@50':>6s} {'MRR':>6s} {'median rank':>11s}")
    tops = {}
    for kind, texts in kinds.items():
        for prefix in ["", "検索クエリ: ", "トピック: "]:
            Q = m.encode([prefix + t for t in texts], normalize_embeddings=True, batch_size=32)
            S = Q @ X.T
            own = S[np.arange(a.n), pick]
            rank = (S > own[:, None]).sum(1) + 1
            tops[(kind, prefix)] = np.argsort(-S, axis=1)[:, :10]
            print(
                f"{kind:9s} {repr(prefix):12s} {np.mean(rank <= 1):6.3f} {np.mean(rank <= 10):6.3f} "
                f"{np.mean(rank <= 50):6.3f} {np.mean(1 / rank):6.3f} {int(np.median(rank)):11d}"
            )
    for kind in kinds:
        base = tops[(kind, "")]
        for prefix in ["検索クエリ: ", "トピック: "]:
            o = np.mean([len(set(x) & set(y)) / 10 for x, y in zip(base, tops[(kind, prefix)])])
            print(f"top-10 overlap with empty prefix ({kind}, {prefix!r}): {o:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["latency", "knn", "prefix"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--repeat", type=int, default=7)
    p.add_argument("--n", type=int, default=500)
    a = p.parse_args()
    {"latency": cmd_latency, "knn": cmd_knn, "prefix": cmd_prefix}[a.cmd](a)
