"""データの読み込みと検索（MCP のライブラリに依存しない部分）。

材料は公開データセット `rma-lab/kaken-atlas-embeddings` だけ。研究者名・所属機関・概要本文はデータセットに
含まれていないので、このサーバは構造的にそれらを返さない。リクエスト時に KAKEN へ取りに行くこともしない。
"""
from __future__ import annotations

import json
import os
import threading
import unicodedata
from importlib import resources
from pathlib import Path

import numpy as np

REPO_ID = "rma-lab/kaken-atlas-embeddings"
REVISION = os.environ.get("KAKEN_ATLAS_REVISION", "v2.0")
SITE = "https://rma-lab.github.io/kaken-atlas"
MODEL = "cl-nagoya/ruri-v3-310m"
MAX_QUERY_TOKENS = 512

META_COLUMNS = [
    "award_number", "kaken_url", "title", "title_en", "keywords", "category", "parent_award",
    "division", "division_name", "shokubun_codes", "start_fy", "end_fy", "old_award_numbers",
    "place_coarse_id", "place_fine_id", "nn1_cosine_distance", "nn15_mean_cosine_distance",
]


def norm(s: str) -> str:
    """字句検索用の正規化（全角・半角と大文字・小文字をそろえる）。"""
    return unicodedata.normalize("NFKC", s).casefold()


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
        self.index = {a: i for i, a in enumerate(t["award_number"])}
        for i, olds in enumerate(t["old_award_numbers"]):
            for o in olds or []:
                self.index.setdefault(o, i)
        self.start_fy = np.asarray(t["start_fy"], dtype=np.int32)
        self.title_n = [norm(x or "") for x in t["title"]]
        self.title_en_n = [norm(x or "") for x in t["title_en"]]
        self.kw_n = [[norm(k) for k in (ks or [])] for ks in t["keywords"]]
        self.kw_joined = ["\n".join(ks) for ks in self.kw_n]
        self.category_n = [norm(x or "") for x in t["category"]]
        self.places = json.loads(resources.files("kaken_atlas_mcp").joinpath("data/placenames_2d.json").read_text("utf-8"))
        self._X: np.ndarray | None = None
        self._model = None
        self._lock = threading.Lock()

    # ---------- 行列とモデル ----------
    @property
    def X(self) -> np.ndarray:
        if self._X is None:
            with self._lock:
                if self._X is None:
                    self._X = self._load_matrix()
        return self._X

    def _load_matrix(self) -> np.ndarray:
        npy = cache_dir() / "embeddings_f32.npy"
        if not npy.exists():
            import pyarrow.parquet as pq

            d = dataset_dir(["embeddings/*"])
            out = np.lib.format.open_memmap(npy.with_suffix(".tmp"), mode="w+", dtype=np.float32, shape=(self.n, 768))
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
    def place(self, i: int) -> dict | None:
        out = {}
        for key in ("coarse", "fine"):
            p = self.places[key].get(str(self.cols[f"place_{key}_id"][i]))
            if p:
                out["region" if key == "coarse" else "subregion"] = p["ja"]
                out["region_en" if key == "coarse" else "subregion_en"] = p["en"]
        return out or None

    def brief(self, i: int) -> dict:
        c = self.cols
        a = c["award_number"][i]
        return {
            "award_number": a,
            "title": c["title"][i],
            "keywords": c["keywords"][i] or [],
            "category": c["category"][i],
            "start_fy": int(c["start_fy"][i]),
            "end_fy": int(c["end_fy"][i]) if c["end_fy"][i] is not None else None,
            "place": self.place(i),
            "map_url": f"{SITE}/map2d/?award={a}",
            "kaken_url": c["kaken_url"][i],
        }

    def detail(self, i: int) -> dict:
        c = self.cols
        a = c["award_number"][i]
        d = self.brief(i)
        d.update(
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
        s = np.asarray(self.X @ q, dtype=np.float32)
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

    def keyword_search(self, query: str, limit: int, offset: int, mask: np.ndarray | None) -> dict:
        terms = [t for t in norm(query).split() if t]
        if not terms:
            return {"total_matches": 0, "match": "all_terms", "projects": []}
        rows = range(self.n) if mask is None else np.flatnonzero(mask).tolist()
        scored: list[tuple[int, int, int]] = []  # (当たった語数, 得点, 行)
        for i in rows:
            ti, kj = self.title_n[i], self.kw_joined[i]
            hit = score = 0
            for t in terms:
                if t in kj:
                    hit += 1
                    score += 4 if t in self.kw_n[i] else 2
                    if t in ti:
                        score += 2
                elif t in ti:
                    hit += 1
                    score += 2
                elif t in self.title_en_n[i]:
                    hit += 1
                    score += 1
            if hit:
                scored.append((hit, score, i))
        full = [x for x in scored if x[0] == len(terms)]
        match = "all_terms"
        if not full and len(terms) > 1:
            best = max((x[0] for x in scored), default=0)
            full = [x for x in scored if x[0] == best]
            match = f"partial ({best} of {len(terms)} terms; no project contains all terms)"
        full.sort(key=lambda x: (-x[1], -int(self.start_fy[x[2]]), x[2]))
        page = full[offset : offset + limit]
        by_fy: dict[int, int] = {}
        for _, _, i in full:
            y = int(self.start_fy[i])
            by_fy[y] = by_fy.get(y, 0) + 1
        return {
            "total_matches": len(full),
            "match": match,
            "matches_by_start_fy": dict(sorted(by_fy.items())),
            "offset": offset,
            "projects": [self.brief(i) for _, _, i in page],
        }
