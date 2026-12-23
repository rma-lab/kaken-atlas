"""KAKEN-ATLAS の MCP サーバ。`kaken-atlas-mcp` で stdio サーバとして起動する。"""
from __future__ import annotations

import argparse


def main() -> None:
    p = argparse.ArgumentParser(prog="kaken-atlas-mcp", description="MCP server for KAKEN-ATLAS (read-only).")
    p.add_argument("--prefetch", action="store_true", help="download the data (and the model, if installed) and exit")
    a = p.parse_args()
    if a.prefetch:
        from .store import Store

        s = Store()
        print(f"metadata: {s.n} projects")
        print(f"embeddings: {s.X.shape}")
        if Store.semantic_available():
            print(f"model: {s.encode('テスト').shape}")
        return
    from .server import build

    build().run("stdio")
