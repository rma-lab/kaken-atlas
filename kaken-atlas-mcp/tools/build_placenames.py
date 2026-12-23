"""地図サイトが表示している LLM の地名を、サーバに同梱する小さな JSON にまとめる。

  uv run python tools/build_placenames.py   （リポジトリの data/processed/ を読む）

データセットの `place_coarse_id` / `place_fine_id` と、`placenames_llm_2d_L0.json` / `_L1.json` の id を対応させる。
座標や山域を再計算したら作り直す（データセットの版と対で管理する）。
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1] / "src/kaken_atlas_mcp/data/placenames_2d.json"

out = {}
for level, key in [(0, "coarse"), (1, "fine")]:
    d = json.loads((ROOT / f"data/processed/placenames_llm_2d_L{level}.json").read_text())
    items = next(v for v in d.values() if isinstance(v, list) and v and isinstance(v[0], dict))
    out[key] = {
        str(p["id"]): {"ja": p["name_ja"], "en": p["name_en"], "n": p["n"], "keywords": p["words"]}
        for p in items
        if p.get("name_ja")
    }
    out[f"{key}_model"] = d.get("model")
OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
print({k: len(v) for k, v in out.items() if isinstance(v, dict)}, OUT.stat().st_size, "bytes")
