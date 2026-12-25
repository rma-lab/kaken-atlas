"""公開用の HTTP の入口（`--http`）を、実際のプロセスとして起動して確かめる。

  KAKEN_ATLAS_DATA_DIR=<データセットのフォルダ> uv run pytest tests/test_http.py
"""
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest
from mcp import Client

from kaken_atlas_mcp.http import Guard, client_ip, coarse_ip

SECRET = "むくみ定量化の秘密の構想"  # ログに残ってはいけない問い合わせ文


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, tmp, **env):
        self.port = free_port()
        self.log = tmp / f"server-{self.port}.log"
        self.url = f"http://127.0.0.1:{self.port}"
        # 意味検索のモデルは使わない構成（公開版と同じ）で試す必要はない。入口だけを見る
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "kaken_atlas_mcp", "--http", "--port", str(self.port)],
            env={**os.environ, **env}, stderr=self.log.open("w"), stdout=subprocess.DEVNULL,
        )
        for _ in range(300):
            try:
                self.get("/health")
                return
            except (urllib.error.URLError, ConnectionError):
                if self.proc.poll() is not None:
                    raise RuntimeError(self.log.read_text())
                time.sleep(0.2)
        raise RuntimeError("server did not start: " + self.log.read_text())

    def get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=5) as r:
            return r.status, r.read().decode()

    def post(self, body: bytes, headers: dict):
        req = urllib.request.Request(self.url + "/mcp", data=body, method="POST", headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    def call(self, coro_fn):
        async def run():
            async with Client(self.url + "/mcp") as c:
                return await coro_fn(c)

        return asyncio.run(run())

    def stop(self) -> str:
        self.proc.terminate()
        self.proc.wait(10)
        return self.log.read_text()


def payload(result) -> dict:
    assert not result.is_error, result
    return result.structured_content if result.structured_content is not None else json.loads(result.content[0].text)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """既定の設定のサーバで一通り呼び、止めてからログを読む。"""
    s = Server(tmp_path_factory.mktemp("http"))
    out = {}
    try:
        out["health"] = s.get("/health")
        out["root"] = s.get("/")

        async def go(c):
            tools = await c.list_tools()
            kw = payload(await c.call_tool("search_keywords", {"query": SECRET + " OR 浮腫", "limit": 3}))
            sim = payload(await c.call_tool("find_similar", {"award_number": "23K28479", "limit": 5}))
            bad = payload(await c.call_tool("find_similar", {"award_number": "99Z99999"}))
            return {"tools": [t.name for t in tools.tools], "instructions": c.instructions, "kw": kw, "sim": sim, "bad": bad}

        out.update(s.call(go))
        init = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode()
        out["evil_origin"] = s.post(init, {"Origin": "https://evil.example"})
        out["evil_host"] = s.post(init, {"Host": "evil.example"})
        out["too_big"] = s.post(b'{"x":"' + b"a" * 70000 + b'"}', {})
    finally:
        out["log"] = s.stop()
    return out


def test_health_and_tools(run):
    status, body = run["health"]
    assert status == 200 and json.loads(body) == {"status": "ok", "data_revision": "v2.0", "projects": 235398}
    assert run["root"][0] == 200 and "/mcp" in run["root"][1]
    assert {"search_keywords", "find_similar", "get_project"} <= set(run["tools"])
    assert "KAKEN-ATLAS" in run["instructions"]


def test_tools_work_over_http(run):
    assert run["kw"]["total_matches"] > 0 and len(run["kw"]["projects"]) == 3
    assert len(run["sim"]["similar_projects"]) == 5 and run["sim"]["map_search_url"]
    assert "error" in run["bad"]


def test_bad_requests_are_refused(run):
    assert run["evil_origin"] == 403  # Origin があって許可外
    assert run["evil_host"] == 421
    assert run["too_big"] == 413  # 本文は 64 KB まで


def test_log_has_no_query_text(run):
    recs = [json.loads(x) for x in run["log"].splitlines() if x.startswith("{")]
    assert [r["tool"] for r in recs] == ["search_keywords", "find_similar", "find_similar"]
    kw, sim, bad = recs
    assert kw["status"] == "ok" and kw["n"] == 3 and kw["total"] == run["kw"]["total_matches"] and kw["input_chars"] == len(SECRET + " OR 浮腫")
    assert sim["status"] == "ok" and sim["n"] == 5 and bad["status"] == "error"
    assert all(set(r) <= {"t", "tool", "input_chars", "from", "status", "ms", "n", "total"} for r in recs)
    assert all(r["from"] == "127.0.0.0/24" for r in recs)
    # 問い合わせ文も課題番号も、ログのどこにも無い
    assert SECRET not in run["log"] and "浮腫" not in run["log"] and "23K28479" not in run["log"]


def test_rate_limit_and_busy_are_tool_errors(tmp_path):
    s = Server(tmp_path, KAKEN_ATLAS_RATE_PER_MINUTE="3")
    try:
        async def go(c):
            return [await c.call_tool("get_project", {"award_number": "23K28479"}) for _ in range(5)]

        rs = s.call(go)
    finally:
        log = s.stop()
    assert [r.is_error for r in rs] == [False, False, False, True, True]
    assert "Rate limit" in rs[3].content[0].text and "try again" in rs[3].content[0].text
    assert log.count('"status":"rate_limited"') == 2


def test_guard_units():
    g = Guard(per_minute=60, max_concurrent=10, trusted_proxies=1)
    assert all(g.allow("a", 0.0) for _ in range(60)) and not g.allow("a", 0.0)
    assert g.allow("b", 0.0)  # 送信元ごと
    assert g.allow("a", 1.0) and not g.allow("a", 1.0)  # 1 秒で 1 回ぶん戻る
    assert coarse_ip("203.0.113.77") == "203.0.113.0/24" and coarse_ip("2001:db8:1:2::3") == "2001:db8:1::/48" and coarse_ip("x") == ""

    class Req:
        def __init__(self, xff):
            self.client = type("C", (), {"host": "10.0.0.1"})()
            self.headers = type("H", (), {"getlist": lambda _, k: xff})()

    # 利用者が自分で付けた値（左）は信じず、前段が足した末尾を取る
    assert client_ip(Req(["1.2.3.4, 198.51.100.9"]), 1) == "198.51.100.9"
    assert client_ip(Req(["1.2.3.4"]), 0) == "10.0.0.1" and client_ip(Req([]), 1) == "10.0.0.1"
