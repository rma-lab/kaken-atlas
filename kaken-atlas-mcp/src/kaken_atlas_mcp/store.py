"""データの読み込みと検索（MCP のライブラリに依存しない部分）。

材料は公開データセット `rma-lab/kaken-atlas-embeddings` だけ。研究者名・所属機関・概要本文はデータセットに
含まれていないので、このサーバは構造的にそれらを返さない。リクエスト時に KAKEN へ取りに行くこともしない。
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import unicodedata
from importlib import resources
from pathlib import Path
from urllib.parse import quote

import numpy as np

REPO_ID = "rma-lab/kaken-atlas-embeddings"
REVISION = os.environ.get("KAKEN_ATLAS_REVISION", "v2.0")
SITE = "https://rma-lab.github.io/kaken-atlas"
MODEL = "cl-nagoya/ruri-v3-310m"
MAX_QUERY_TOKENS = 512
# 行列の持ち方。f32 = 723 MB・探索 11 ms、f16 = 362 MB・探索 35 ms（M3 での実測。上位 11 件の重なりは平均 0.9955）。
# f16 が速いのは半精度の変換命令を使える CPU（Apple Silicon など）だけ。x86 のクラウドでは 1 回 1 秒を超えた
MATRIX = os.environ.get("KAKEN_ATLAS_MATRIX", "f32")
KAKEN_URL = "https://kaken.nii.ac.jp/ja/grant/KAKENHI-PROJECT-{}/"

META_COLUMNS = [
    "award_number", "kaken_url", "title", "title_en", "keywords", "category", "parent_award",
    "division", "division_name", "shokubun_codes", "start_fy", "end_fy", "old_award_numbers",
    "place_coarse_id", "place_fine_id", "nn1_cosine_distance", "nn15_mean_cosine_distance",
    "umap2d_x", "umap2d_y",
]
MAP_UNIT = 1000  # 会話の中の小さな地図に渡す位置の刻み（下地の範囲を 0..1000 に直した整数。x は右向き、y は下向き）
MAP_POINTS_MAX = 3000  # 小さな地図に描く点の上限（超えたら等間隔に間引く）


def norm(s: str) -> str:
    """字句検索用の正規化（全角・半角と大文字・小文字をそろえる）。"""
    return unicodedata.normalize("NFKC", s).casefold()


_SPACE = " \u3000\t\n"
_QUOTES = '"\u201c\u201d\uff02'


def parse_query(raw: str) -> list[list[tuple[str, bool]]]:
    """検索語 → 節の配列。地図サイトの検索欄（index.template.html の parseQuery）と同じ書き方にそろえる。

    空白で AND、`OR`（または `|`、`a|b`）で OR、語の先頭の `-` で除外、`"…"` で空白を含む句。OR は AND より強く結ぶ
    （`a b OR c` = a AND (b OR c)）。節 = AND で結ぶ単位、節の中は OR で結ぶ項 (正規化済みの文字列, 除外か)。
    正規表現（`/…/`）はサーバでは受けない（外から来る式を全件に当てるのは重くなり得る）。
    """
    toks: list[tuple[str, bool] | None] = []  # None は OR
    i, n = 0, len(raw)
    while i < n:
        ch = raw[i]
        if ch in _SPACE:
            i += 1
            continue
        neg = False
        if ch in "-\uff0d" and i + 1 < n and raw[i + 1] not in _SPACE:
            neg = True
            i += 1
            ch = raw[i]
        if ch in _QUOTES:
            j = i + 1
            while j < n and raw[j] not in _QUOTES:
                j += 1
            ph = norm(raw[i + 1 : j])
            i = j + 1
            if ph:
                toks.append((ph, neg))
            continue
        j = i
        while j < n and raw[j] not in _SPACE:
            j += 1
        w = raw[i:j]
        i = j
        if w in ("OR", "or", "|", "\uff5c"):
            toks.append(None)
            continue
        for k, a in enumerate(x for x in re.split("[|\uff5c]", w) if x):
            if k:
                toks.append(None)
            toks.append((norm(a), neg))
    clauses: list[list[tuple[str, bool]]] = []
    pend_or = False
    for t in toks:
        if t is None:
            pend_or = bool(clauses)
            continue
        if pend_or and clauses:
            clauses[-1].append(t)
        else:
            clauses.append([t])
        pend_or = False
    return clauses


def cache_dir() -> Path:
    base = os.environ.get("KAKEN_ATLAS_CACHE") or os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
    d = Path(base) / "kaken-atlas-mcp" / REVISION
    d.mkdir(parents=True, exist_ok=True)
    return d


def dataset_dir(patterns: list[str]) -> Path:
    """データセットのフォルダ。`KAKEN_ATLAS_DATA_DIR` があればそれを使い、なければ Hugging Face から取得する。"""
    local = os.environ.get("KAKEN_ATLAS_DATA_DIR")
    if local:
        return Path(local)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(REPO_ID, repo_type="dataset", revision=REVISION, allow_patterns=patterns))


class Store:
    """メタデータは起動時、埋め込み行列とモデルは最初に必要になったときに読む。"""

    def __init__(self) -> None:
        import pyarrow.parquet as pq

        d = dataset_dir(["metadata/*"])
        t = pq.read_table(sorted((d / "metadata").glob("*.parquet")), columns=META_COLUMNS).to_pydict()
        self.cols = t
        self.n = len(t["award_number"])
        # 常駐メモリを減らす（公開版は小さなコンテナで動かす）。キーワードは改行でつないだ 1 本の文字列で持ち、
        # 値の種類が少ない列は同じ文字列を共有し、KAKEN の URL は課題番号から組み立てられるなら持たない。
        kws = t.pop("keywords")
        self.kw_raw = ["\n".join(ks) if ks else "" for ks in kws]
        self.kw_joined = [f"\n{norm(k)}\n" if k else "" for k in self.kw_raw]  # 前後の改行は完全一致の判定用
        del kws
        for c in ("category", "division", "division_name"):
            t[c] = [sys.intern(x) if x else x for x in t[c]]
        if all(u == KAKEN_URL.format(a) for a, u in zip(t["award_number"], t["kaken_url"])):
            t["kaken_url"] = None
        self.index = {a: i for i, a in enumerate(t["award_number"])}
        for i, olds in enumerate(t["old_award_numbers"]):
            for o in olds or []:
                self.index.setdefault(o, i)
        self.start_fy = np.asarray(t["start_fy"], dtype=np.int32)
        self.title_n = [norm(x or "") for x in t["title"]]
        self.title_en_n = [norm(x or "") for x in t["title_en"]]
        self.category_n = [sys.intern(norm(x or "")) for x in t["category"]]
        self.places = json.loads(resources.files("kaken_atlas_mcp").joinpath("data/placenames_2d.json").read_text("utf-8"))
        # 小さな地図での位置。下地の画像（tools/build_backdrop.py）と同じ範囲で 0..MAP_UNIT の整数にする
        b = json.loads(resources.files("kaken_atlas_mcp").joinpath("data/map_backdrop.json").read_text("utf-8"))
        x = np.asarray(t.pop("umap2d_x"), dtype=np.float64)
        y = np.asarray(t.pop("umap2d_y"), dtype=np.float64)
        self.map_xy = np.stack([
            np.clip(np.rint((x - b["x0"]) / (b["x1"] - b["x0"]) * MAP_UNIT), 0, MAP_UNIT),
            np.clip(np.rint((b["y1"] - y) / (b["y1"] - b["y0"]) * MAP_UNIT), 0, MAP_UNIT),
        ], axis=1).astype(np.int16)
        self._X: np.ndarray | None = None
        self._model = None
        self._lock = threading.Lock()
        import pyarrow as pa

        pa.default_memory_pool().release_unused()

    # ---------- 行列とモデル ----------
    @property
    def X(self) -> np.ndarray:
        if self._X is None:
            with self._lock:
                if self._X is None:
                    self._X = self._load_matrix()
        return self._X

    def _load_matrix(self) -> np.ndarray:
        if MATRIX not in ("f32", "f16"):
            raise RuntimeError(f"KAKEN_ATLAS_MATRIX must be f32 or f16, not {MATRIX!r}")
        dtype = np.float32 if MATRIX == "f32" else np.float16
        npy = cache_dir() / f"embeddings_{MATRIX}.npy"
        if not npy.exists():
            import pyarrow.parquet as pq

            d = dataset_dir(["embeddings/*"])
            out = np.lib.format.open_memmap(npy.with_suffix(".tmp"), mode="w+", dtype=dtype, shape=(self.n, 768))
            row = 0
            for f in sorted((d / "embeddings").glob("*.parquet")):
                t = pq.read_table(f)
                if t.column("award_number").to_pylist() != self.cols["award_number"][row : row + len(t)]:
                    raise RuntimeError(f"row order mismatch between metadata and {f.name}")
                e = t.column("embedding").combine_chunks()
                out[row : row + len(t)] = e.values.to_numpy(zero_copy_only=False).reshape(len(t), 768)
                row += len(t)
            if row != self.n:
                raise RuntimeError(f"embedding rows {row} != metadata rows {self.n}")
            out.flush()
            del out
            npy.with_suffix(".tmp").rename(npy)
        return np.load(npy, mmap_mode="r")

    def row(self, i: int) -> np.ndarray:
        return np.array(self.X[i], dtype=np.float32)

    def scores(self, q: np.ndarray) -> np.ndarray:
        """全課題との内積。float16 の行列は BLAS に乗らないので、小分けに float32 へ直して掛ける。"""
        X = self.X
        if X.dtype == np.float32:
            return np.asarray(X @ q, dtype=np.float32)
        step = 4096
        out = np.empty(self.n, dtype=np.float32)
        buf = np.empty((step, X.shape[1]), dtype=np.float32)
        for a in range(0, self.n, step):
            b = min(a + step, self.n)
            buf[: b - a] = X[a:b]
            out[a:b] = buf[: b - a] @ q
        return out

    @staticmethod
    def semantic_available() -> bool:
        from importlib.util import find_spec

        return find_spec("sentence_transformers") is not None

    def encode(self, text: str) -> np.ndarray:
        """問い合わせ文を Ruri v3 で埋め込む。コーパスと同じ空の接頭辞（実測で接頭辞つきとの差はわずか）。"""
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(MODEL, device=os.environ.get("KAKEN_ATLAS_DEVICE", "cpu"))
                self._model.max_seq_length = MAX_QUERY_TOKENS
            return self._model.encode([text], normalize_embeddings=True)[0].astype(np.float32)

    # ---------- 絞り込み ----------
    def mask(self, fy_from: int | None, fy_to: int | None, category: str | None, division: str | None) -> np.ndarray | None:
        m = None
        if fy_from is not None or fy_to is not None:
            m = (self.start_fy >= (fy_from or 0)) & (self.start_fy <= (fy_to or 9999))
        if category:
            c = norm(category)
            mc = np.fromiter((c in x for x in self.category_n), dtype=bool, count=self.n)
            m = mc if m is None else m & mc
        if division:
            dv = division.strip().upper()
            md = np.fromiter((x == dv for x in self.cols["division"]), dtype=bool, count=self.n)
            m = md if m is None else m & md
        return m

    # ---------- 出力 ----------
    def neighbourhood(self, i: int, wide: bool = False) -> dict | None:
        """課題がある場所の地名（周辺の課題から付けた名前で、その課題の分類ではない）。

        一覧では細かい山域の名前だけを返す。粗い山域の名前は範囲が広く、個々の課題の分類と読まれて違和感を生むので
        （符号理論の課題に「凝縮系物質の量子物性」など）、`wide` のとき＝ get_project だけで添える。
        """
        out = {}
        fine = self.places["fine"].get(str(self.cols["place_fine_id"][i]))
        if fine:
            out["name"], out["name_en"] = fine["ja"], fine["en"]
        if wide:
            coarse = self.places["coarse"].get(str(self.cols["place_coarse_id"][i]))
            if coarse:
                out["wider_region"], out["wider_region_en"] = coarse["ja"], coarse["en"]
        return out or None

    def brief(self, i: int) -> dict:
        c = self.cols
        a = c["award_number"][i]
        return {
            "award_number": a,
            "title": c["title"][i],
            "keywords": self.kw_raw[i].split("\n") if self.kw_raw[i] else [],
            "category": c["category"][i],
            "start_fy": int(c["start_fy"][i]),
            "end_fy": int(c["end_fy"][i]) if c["end_fy"][i] is not None else None,
            "map_neighbourhood": self.neighbourhood(i),
            "map_xy": self.map_xy[i].tolist(),
            "map_url": f"{SITE}/map2d/?award={a}",
            "kaken_url": c["kaken_url"][i] if c["kaken_url"] else KAKEN_URL.format(a),
        }

    def detail(self, i: int) -> dict:
        c = self.cols
        a = c["award_number"][i]
        d = self.brief(i)
        d.update(
            map_neighbourhood=self.neighbourhood(i, wide=True),
            title_en=c["title_en"][i],
            parent_award=c["parent_award"][i],
            old_award_numbers=c["old_award_numbers"][i] or [],
            review_division=c["division"][i],
            review_division_name=c["division_name"][i],
            review_section_codes=c["shokubun_codes"][i] or [],
            nearest_neighbor_cosine_distance=round(float(c["nn1_cosine_distance"][i]), 4),
            mean_cosine_distance_to_15_nearest=round(float(c["nn15_mean_cosine_distance"][i]), 4),
            map_urls={v: f"{SITE}/{v}/?award={a}" for v in ("map2d", "map3d", "globe")},
        )
        return d

    # ---------- 検索 ----------
    def lookup(self, award_number: str) -> int | None:
        a = unicodedata.normalize("NFKC", award_number).strip().upper()
        a = a.removeprefix("KAKENHI-PROJECT-").removeprefix("JP")
        return self.index.get(a)

    def nearest(self, q: np.ndarray, limit: int, mask: np.ndarray | None, exclude: int | None = None) -> list[dict]:
        s = self.scores(q)
        if mask is not None:
            s = np.where(mask, s, -np.inf)
        if exclude is not None:
            s[exclude] = -np.inf
        k = min(limit, self.n - 1)
        idx = np.argpartition(-s, k)[:k]
        idx = idx[np.argsort(-s[idx])]
        out = []
        for rank, i in enumerate(idx, 1):
            if not np.isfinite(s[i]):
                break
            out.append({"rank": rank, "cosine_similarity": round(float(s[i]), 3), **self.brief(int(i))})
        return out

    def _term_score(self, t: str, i: int) -> int:
        """語が当たった場所による得点（0 は当たらず）。キーワードの完全一致 4、部分一致 2、題名 +2、英題のみ 1。"""
        ti = self.title_n[i]
        kw = self.kw_joined[i]
        if t in kw:
            return (4 if f"\n{t}\n" in kw else 2) + (2 if t in ti else 0)
        if t in ti:
            return 2
        return 1 if t in self.title_en_n[i] else 0

    def map_awards_url(self, awards: list[str]) -> str | None:
        """課題番号を OR で並べて地図を開く URL（地図の検索欄は課題番号にも当たる）。その課題だけが色つきで残る。"""
        return f"{SITE}/map2d/?q={quote('|'.join(awards), safe='')}" if awards else None

    def map_search_url(self, query: str, fy_from: int | None, fy_to: int | None) -> str:
        """同じ検索語で地図を開く URL（該当する課題だけが色つきで残る）。年度の絞り込みは `fy=` で渡す。"""
        url = f"{SITE}/map2d/?q={quote(query.strip(), safe='')}"
        if fy_from is not None or fy_to is not None:
            lo, hi = int(self.start_fy.min()), int(self.start_fy.max())
            a, b = max(fy_from or lo, lo), min(fy_to or hi, hi)
            if a <= b:
                url += f"&fy={a}" if a == b else f"&fy={a}-{b}"
        return url

    def keyword_search(
        self, query: str, limit: int, offset: int, mask: np.ndarray | None,
        fy_from: int | None = None, fy_to: int | None = None, category: str | None = None,
    ) -> dict:
        full, match = self._matches(query, mask)
        if full is None:
            return {"total_matches": 0, "match": "all_terms", "projects": []}
        page = full[offset : offset + limit]
        by_fy: dict[int, int] = {}
        for _, _, i in full:
            y = int(self.start_fy[i])
            by_fy[y] = by_fy.get(y, 0) + 1
        out = {
            "total_matches": len(full),
            "match": match,
            "matches_by_start_fy": dict(sorted(by_fy.items())),
        }
        if full and match == "all_terms":
            out["map_search_url"] = self.map_search_url(query, fy_from, fy_to)
            note = "Opens the map with the projects matching this query highlighted and the rest greyed out."
            if category:
                note += " The category filter is not applied on the map; the user can set it there."
            out["map_search_note"] = note
        out["offset"] = offset
        out["projects"] = [self.brief(i) for _, _, i in page]
        return out

    def match_points(self, query: str, mask: np.ndarray | None) -> dict:
        """字句検索に当たった課題すべての、小さな地図での位置（課題の中身は返さない）。多いときは等間隔に間引く。"""
        full, match = self._matches(query, mask)
        if not full or match != "all_terms":
            return {"total": 0, "shown": 0, "xy": []}
        rows = np.fromiter((i for _, _, i in full), dtype=np.int64, count=len(full))
        if len(rows) > MAP_POINTS_MAX:
            rows = rows[np.linspace(0, len(rows) - 1, MAP_POINTS_MAX).astype(np.int64)]
        return {"total": len(full), "shown": int(len(rows)), "xy": self.map_xy[rows].reshape(-1).tolist()}

    def _matches(self, query: str, mask: np.ndarray | None) -> tuple[list[tuple[int, int, int]] | None, str]:
        """検索語に当たった課題を並べ替えて返す（満たした節の数, 得点, 行）。除外だけの式は None。"""
        clauses = parse_query(query)
        if not any(not neg for cl in clauses for _, neg in cl):  # 除外だけの式は全件に近くなるので受けない
            return None, "all_terms"
        rows = range(self.n) if mask is None else np.flatnonzero(mask).tolist()
        scored: list[tuple[int, int, int]] = []  # (満たした節の数, 得点, 行)
        for i in rows:
            hit = score = 0
            for cl in clauses:
                best = -1
                for t, neg in cl:
                    sc = self._term_score(t, i)
                    if neg:
                        if sc == 0:
                            best = max(best, 0)
                    elif sc:
                        best = max(best, sc)
                if best >= 0:
                    hit += 1
                    score += best
            if score:
                scored.append((hit, score, i))
        full = [x for x in scored if x[0] == len(clauses)]
        match = "all_terms"
        if not full and len(clauses) > 1:
            best_hit = max((x[0] for x in scored), default=0)
            full = [x for x in scored if x[0] == best_hit]
            match = f"partial ({best_hit} of {len(clauses)} terms; no project satisfies all terms)"
        full.sort(key=lambda x: (-x[1], -int(self.start_fy[x[2]]), x[2]))
        return full, match
