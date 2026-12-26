"""公開用の入口: Streamable HTTP・ステートレス・認証なし（`kaken-atlas-mcp --http`）。

認証を付けない代わりに、ここで守るもの:
- Host と Origin の検証（Origin の無い要求＝サーバ間通信は通し、あって許可外のものだけ拒む）
- 本文の大きさの上限、ツール呼び出しの回数制限（送信元ごと）と同時実行数の上限
- ログに問い合わせ文を残さない（残すのは時刻・ツール名・所要時間・件数・入力の長さ・切り詰めた送信元）

設定はすべて環境変数（README の表）。
"""
from __future__ import annotations

import ipaddress
import json
import os
import sys
import time
from typing import Any

from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import CallToolResult, TextContent

from .store import REVISION, SITE

MAX_BODY = 64 * 1024
LOCAL_HOSTS = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
LOCAL_ORIGINS = ["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"]


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name) or default)


def _list(name: str, default: list[str]) -> list[str]:
    v = os.environ.get(name)
    return [x.strip() for x in v.split(",") if x.strip()] if v else default


def client_ip(request: Any, trusted_proxies: int) -> str:
    """送信元のアドレス。前段のプロキシが `X-Forwarded-For` の末尾に足した分だけを信じる。

    利用者が自分で付けた `X-Forwarded-For` は左側に残るので、右から `trusted_proxies` 番目を取る
    （Cloud Run は 1）。0 なら接続元そのもの。
    """
    if request is None:
        return ""
    if trusted_proxies > 0:
        parts = [x.strip() for x in ",".join(request.headers.getlist("x-forwarded-for")).split(",") if x.strip()]
        if len(parts) >= trusted_proxies:
            return parts[-trusted_proxies]
    return request.client.host if request.client else ""


def coarse_ip(ip: str) -> str:
    """ログ用に切り詰めた送信元（IPv4 は /24、IPv6 は /48）。"""
    try:
        a = ipaddress.ip_address(ip)
    except ValueError:
        return ""
    return str(ipaddress.ip_network(f"{a}/{24 if a.version == 4 else 48}", strict=False))


def _error(text: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=True)


def _outcome(result: Any) -> tuple[Any, bool]:
    """ツールの結果から（返した JSON、エラーか）を取り出す。件数をログに書くためだけに読む。"""
    if not isinstance(result, dict):
        result = result.model_dump(by_alias=True) if hasattr(result, "model_dump") else {}
    sc = result.get("structuredContent")
    if sc is None:
        try:
            sc = json.loads(result["content"][0]["text"])
        except (KeyError, IndexError, TypeError, ValueError):
            sc = None
    return sc, bool(result.get("isError"))


class Guard:
    """ツール呼び出しの回数制限・同時実行数の上限・ログ（MCP のミドルウェア）。

    回数制限は送信元ごとのトークンバケツ（1 分あたり `per_minute` 回、ためられるのも同じ数）。claude.ai などからの
    呼び出しは提供元の共有アドレスからまとめて届くので、送信元ごとの上限だけに頼らず、全体の同時実行数でも抑える。
    超えたときはプロトコルのエラーではなくツールのエラーを返す（呼び出した AI が待って再試行できる）。
    状態はこのプロセスの中だけにある。インスタンスが 1 つという前提（最大インスタンス数 1）。
    """

    def __init__(self, per_minute: int, max_concurrent: int, trusted_proxies: int, log=None) -> None:
        self.per_minute = per_minute
        self.max_concurrent = max_concurrent
        self.trusted_proxies = trusted_proxies
        self.buckets: dict[str, tuple[float, float]] = {}  # 送信元 → (残り, 最後に見た時刻)
        self.running = 0
        self.log = log or self._stderr

    @staticmethod
    def _stderr(rec: dict) -> None:
        print(json.dumps(rec, ensure_ascii=False, separators=(",", ":")), file=sys.stderr, flush=True)

    def allow(self, ip: str, now: float) -> bool:
        if self.per_minute <= 0:
            return True
        cap = float(self.per_minute)
        left, seen = self.buckets.get(ip, (cap, now))
        left = min(cap, left + (now - seen) * cap / 60.0)
        ok = left >= 1.0
        self.buckets[ip] = (left - 1.0 if ok else left, now)
        if len(self.buckets) > 10000:  # 満杯に戻った送信元は忘れる
            self.buckets = {k: v for k, v in self.buckets.items() if v[0] + (now - v[1]) * cap / 60.0 < cap}
        return ok

    async def __call__(self, ctx, call_next):
        if ctx.method != "tools/call" or ctx.request is None:
            return await call_next(ctx)
        params = ctx.params or {}
        args = params.get("arguments") or {}
        ip = client_ip(ctx.request, self.trusted_proxies)
        rec = {
            "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "tool": str(params.get("name"))[:64],
            # 問い合わせ文そのものは残さない。長さだけ
            "input_chars": sum(len(v) for v in args.values() if isinstance(v, str)) if isinstance(args, dict) else 0,
            "from": coarse_ip(ip),
        }
        t0 = time.monotonic()
        if not self.allow(ip, t0):
            self.log({**rec, "status": "rate_limited"})
            return _error(
                f"Rate limit: this server accepts {self.per_minute} tool calls per minute from one address. "
                "Wait about 10 seconds and try again."
            )
        if self.running >= self.max_concurrent:
            self.log({**rec, "status": "busy"})
            return _error("The server is busy. Wait a few seconds and try again.")
        self.running += 1
        try:
            result = await call_next(ctx)
        except BaseException as e:
            self.log({**rec, "status": "exception", "error": type(e).__name__, "ms": round((time.monotonic() - t0) * 1e3)})
            raise
        finally:
            self.running -= 1
        sc, is_error = _outcome(result)
        rec["status"] = "error" if is_error or (isinstance(sc, dict) and "error" in sc) else "ok"
        rec["ms"] = round((time.monotonic() - t0) * 1e3)
        if isinstance(sc, dict):
            rows = sc.get("projects", sc.get("similar_projects"))
            if isinstance(rows, list):
                rec["n"] = len(rows)
            if "total_matches" in sc:
                rec["total"] = sc["total_matches"]
        self.log(rec)
        return result


def create_app(log=None):
    """ASGI アプリ（`/mcp` と `/health`）。uvicorn などに渡す。"""
    from starlette.responses import JSONResponse, PlainTextResponse

    from .server import build, store

    guard = Guard(
        per_minute=_int("KAKEN_ATLAS_RATE_PER_MINUTE", 60),
        max_concurrent=_int("KAKEN_ATLAS_MAX_CONCURRENT", 10),
        trusted_proxies=_int("KAKEN_ATLAS_TRUSTED_PROXIES", 0),
        log=log,
    )
    mcp = build(middleware=[guard])

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request):
        return JSONResponse({"status": "ok", "data_revision": REVISION, "projects": store().n})

    @mcp.custom_route("/", methods=["GET"])
    async def root(request):
        return PlainTextResponse(
            "KAKEN-ATLAS MCP server (read-only, no sign-in).\n"
            "Add the URL of this server ending in /mcp to an AI assistant as a custom connector.\n"
            f"Map: {SITE}/\n"
        )

    hosts = _list("KAKEN_ATLAS_ALLOWED_HOSTS", LOCAL_HOSTS)
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        # "*" は Host を見ない（前段がホスト名で振り分けている場合。Cloud Run はそう）
        validate_host=hosts != ["*"],
        allowed_hosts=[] if hosts == ["*"] else hosts,
        allowed_origins=_list("KAKEN_ATLAS_ALLOWED_ORIGINS", LOCAL_ORIGINS),
    )
    app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        json_response=True,
        stateless_http=True,
        max_request_body_size=MAX_BODY,
        transport_security=security,
    )
    app.state.guard = guard
    return app


def serve(host: str, port: int) -> None:
    import uvicorn

    from .server import store

    t0 = time.monotonic()
    s = store()  # 最初の要求を待たせないよう、メタデータと行列を先に開く
    t1 = time.monotonic()
    # 行列はメモリマップなので、最初の全数探索でファイル全体を読みに行く（Cloud Run の実測で約 10 秒）。
    # 受付を始める前に空の探索を 1 回して読み込んでおく。裏のスレッドでは進まない（Cloud Run は要求の処理中と
    # 起動中しか CPU を割り当てない）。行列を丸ごとメモリに読む方法は、メモリが二重に数えられて 2 GiB を使い切った
    import numpy as np

    s.scores(np.zeros(s.X.shape[1], dtype=np.float32))
    print(f"kaken-atlas-mcp: metadata {t1 - t0:.1f} s, matrix {time.monotonic() - t1:.1f} s", file=sys.stderr, flush=True)
    print(f"kaken-atlas-mcp: {s.n} projects, data {REVISION}, http://{host}:{port}/mcp", file=sys.stderr, flush=True)
    # アクセスログは出さない（ツール呼び出しは Guard が 1 行ずつ出す。問い合わせ文は残さない）
    uvicorn.run(create_app(), host=host, port=port, access_log=False, log_level="warning")
