"""KAKEN-ATLAS の MCP サーバ。`kaken-atlas-mcp` で stdio サーバ、`kaken-atlas-mcp --http` で HTTP サーバとして起動する。"""
from __future__ import annotations

import argparse
import os


def main() -> None:
    p = argparse.ArgumentParser(prog="kaken-atlas-mcp", description="MCP server for KAKEN-ATLAS (read-only).")
    p.add_argument("--prefetch", action="store_true", help="download the data (and the model, if installed) and exit")
    p.add_argument("--http", action="store_true", help="serve over Streamable HTTP (stateless, no sign-in) instead of stdio")
    p.add_argument("--host", default="127.0.0.1", help="address to bind with --http (default 127.0.0.1)")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT") or 8000), help="port with --http (default $PORT or 8000)")
    a = p.parse_args()
    if a.prefetch:
        from .store import Store

        s = Store()
        print(f"metadata: {s.n} projects")
        print(f"embeddings: {s.X.shape}")
        if Store.semantic_available():
            print(f"model: {s.encode('テスト').shape}")
        return
    if a.http:
        from .http import serve

        serve(a.host, a.port)
        return
    from .server import build

    build().run("stdio")
