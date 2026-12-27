"""サーバを実際のプロセスとして起動し、MCP のクライアントからツールを呼ぶ。

  KAKEN_ATLAS_DATA_DIR=<データセットのフォルダ> uv run pytest
  （指定しなければ Hugging Face から取得する。初回は約 700 MB のダウンロード）
"""
import asyncio
import json
import os
import re
import sys

import pytest
from mcp import Client, StdioServerParameters

N = 235398
# 方針: 研究者名・所属機関は返さない。出力の項目名に紛れ込んでいないことを見る
FORBIDDEN_KEYS = re.compile(r"researcher|member|investigator|institution|affiliation|university|name_kana|氏名|機関|所属", re.I)


def call(coro_fn):
    async def run():
        params = StdioServerParameters(command=sys.executable, args=["-m", "kaken_atlas_mcp"], env=dict(os.environ))
        async with Client(params) as c:
            return await coro_fn(c)

    return asyncio.run(run())


def payload(result) -> dict:
    assert not result.is_error, result
    if result.structured_content is not None:
        return result.structured_content
    return json.loads(result.content[0].text)


def keys(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k
            yield from keys(v)
    elif isinstance(o, list):
        for v in o:
            yield from keys(v)


@pytest.fixture(scope="module")
def results():
    async def go(c):
        tools = await c.list_tools()
        out = {"tools": tools.tools, "instructions": c.instructions}
        out["kw"] = payload(await c.call_tool("search_keywords", {"query": "量子 誤り訂正", "limit": 5}))
        out["kw_en"] = payload(await c.call_tool("search_keywords", {"query": "Quantum Error Correction", "limit": 3}))
        out["kw_fy"] = payload(await c.call_tool("search_keywords", {"query": "量子", "fy_from": 2026, "category": "若手", "limit": 50}))
        out["kw_or"] = payload(await c.call_tool("search_keywords", {"query": "量子誤り訂正 OR 量子エラー訂正|誤り耐性量子計算", "limit": 50}))
        out["kw_one"] = payload(await c.call_tool("search_keywords", {"query": "量子誤り訂正", "limit": 50}))
        out["kw_neg"] = payload(await c.call_tool("search_keywords", {"query": "量子誤り訂正 -ホログラフィー", "limit": 50}))
        out["kw_phrase"] = payload(await c.call_tool("search_keywords", {"query": '"quantum error correction"', "limit": 5}))
        out["kw_onlyneg"] = payload(await c.call_tool("search_keywords", {"query": "-量子"}))
        out["kw_none"] = payload(await c.call_tool("search_keywords", {"query": "zzzqqqxxx"}))
        out["sim"] = payload(await c.call_tool("find_similar", {"award_number": "23K28479", "limit": 10}))
        out["sim_old"] = payload(await c.call_tool("find_similar", {"award_number": "23h03791", "limit": 3, "fy_from": 2026}))
        out["sim_bad"] = payload(await c.call_tool("find_similar", {"award_number": "99Z99999"}))
        out["get"] = payload(await c.call_tool("get_project", {"award_number": "KAKENHI-PROJECT-23K28479"}))
        out["too_many"] = await c.call_tool("search_keywords", {"query": "量子", "limit": 500})
        out["points"] = payload(await c.call_tool("map_points", {"query": "量子誤り訂正"}))
        out["points_many"] = payload(await c.call_tool("map_points", {"query": "機械学習"}))
        out["view"] = (await c.read_resource("ui://kaken-atlas/map.html")).contents[0]
        if any(t.name == "search_by_text" for t in tools.tools):
            out["text"] = payload(await c.call_tool("search_by_text", {"text": "むくみを定量的に測って障害のある人の健康管理に役立てる", "limit": 10}))
        return out

    return call(go)


def test_tools_are_read_only(results):
    names = {t.name for t in results["tools"]}
    assert {"search_keywords", "find_similar", "get_project"} <= names
    for t in results["tools"]:
        assert t.annotations.read_only_hint is True and t.annotations.destructive_hint is False, t.name
        assert len(t.name) <= 64 and len(t.description) < 4096
    assert len(results["instructions"]) < 4096  # Claude Code は 4,096 文字で切る


def test_keyword_search(results):
    r = results["kw"]
    assert r["match"] == "all_terms" and 20 < r["total_matches"] < 500 and len(r["projects"]) == 5
    assert sum(r["matches_by_start_fy"].values()) == r["total_matches"]
    p = r["projects"][0]
    assert "量子" in p["title"] + "".join(p["keywords"])
    assert p["map_url"] == f"https://rma-lab.github.io/kaken-atlas/map2d/?award={p['award_number']}"
    assert p["kaken_url"].startswith("https://kaken.nii.ac.jp/")
    assert results["kw_en"]["total_matches"] > 0  # 大文字・小文字を区別しない
    assert all(q["start_fy"] == 2026 and "若手" in q["category"] for q in results["kw_fy"]["projects"])
    assert results["kw_none"]["total_matches"] == 0 and results["kw_none"]["projects"] == []


def test_query_syntax_and_map_link(results):
    one, either, neg = results["kw_one"], results["kw_or"], results["kw_neg"]
    assert either["total_matches"] > one["total_matches"] > neg["total_matches"] > 0  # OR は広げ、除外は狭める
    assert all("ホログラフィー" not in p["title"] + "".join(p["keywords"]) for p in neg["projects"])
    assert results["kw_phrase"]["total_matches"] > 0
    assert results["kw_onlyneg"]["total_matches"] == 0  # 除外だけの式は受けない
    # 検索結果の全体を地図で見るリンク（地図サイトの ?q= と ?fy= に合わせる）
    from urllib.parse import parse_qs, urlsplit

    u = urlsplit(either["map_search_url"])
    assert u.path == "/kaken-atlas/map2d/" and parse_qs(u.query)["q"] == ["量子誤り訂正 OR 量子エラー訂正|誤り耐性量子計算"]
    assert parse_qs(urlsplit(results["kw_fy"]["map_search_url"]).query)["fy"] == ["2026"]
    assert "category" in results["kw_fy"]["map_search_note"]
    assert "map_search_url" not in results["kw_none"]


def test_find_similar(results):
    r = results["sim"]
    assert r["query_project"]["award_number"] == "23K28479"
    s = r["similar_projects"]
    assert len(s) == 10 and all(x["award_number"] != "23K28479" for x in s)
    sims = [x["cosine_similarity"] for x in s]
    assert sims == sorted(sims, reverse=True) and 0.7 < sims[-1] <= sims[0] < 1.0
    assert any("浮腫" in x["title"] or "むくみ" in x["title"] for x in s[:5])
    old = results["sim_old"]  # 旧課題番号（小文字）でも引ける。絞り込みは近傍側に掛かる
    assert old["query_project"]["award_number"] == "23K28479"
    assert all(x["start_fy"] >= 2026 for x in old["similar_projects"])
    assert "error" in results["sim_bad"]
    # 近い課題をまとめて地図で見るリンク（課題番号を | で並べる）。一覧の地名は細かい山域だけ
    from urllib.parse import parse_qs, urlsplit

    nums = parse_qs(urlsplit(r["map_search_url"]).query)["q"][0].split("|")
    assert nums == ["23K28479"] + [x["award_number"] for x in s]
    assert all("wider_region" not in (x["map_neighbourhood"] or {}) for x in s)


def test_get_project(results):
    g = results["get"]
    assert g["award_number"] == "23K28479" and g["old_award_numbers"] == ["23H03791"]
    assert set(g["map_urls"]) == {"map2d", "map3d", "globe"}
    assert g["map_neighbourhood"]["name"] and g["map_neighbourhood"]["wider_region"]


def test_in_chat_map(results):
    """会話の中の小さな地図（MCP Apps）: ツールに画面がひも付き、画面は外へ何も取りに行かず、位置が渡る。"""
    tools = {t.name: t for t in results["tools"]}
    for name in ("search_keywords", "find_similar", "get_project"):
        assert tools[name].meta["ui"]["resourceUri"] == "ui://kaken-atlas/map.html"
    assert tools["map_points"].meta["ui"]["visibility"] == ["app"]  # 画面だけが呼ぶ。モデルには見せない
    view = results["view"]
    assert view.mime_type == "text/html;profile=mcp-app"
    html = view.text
    assert "__BACKDROP__" not in html and "__ASPECT__" not in html and "data:image/png;base64," in html
    assert len(html) < 200_000
    # 既定の CSP では外への通信も外部の画像・スクリプトも使えない。画面が頼っていないことを見る
    assert not re.search(r"""(src|href)=["']https?://""", html) and "fetch(" not in html and "XMLHttpRequest" not in html
    for p in results["kw"]["projects"] + results["sim"]["similar_projects"] + [results["sim"]["query_project"], results["get"]]:
        x, y = p["map_xy"]
        assert 0 <= x <= 1000 and 0 <= y <= 1000
    pts = results["points"]
    assert pts["total"] == results["kw_one"]["total_matches"] == pts["shown"] and len(pts["xy"]) == 2 * pts["shown"]
    listed = {tuple(p["map_xy"]) for p in results["kw_one"]["projects"]}
    assert listed <= set(zip(pts["xy"][0::2], pts["xy"][1::2]))
    many = results["points_many"]
    assert many["total"] > many["shown"] == 3000 and len(many["xy"]) == 6000  # 多いときは間引く


def test_limits_are_enforced(results):
    assert results["too_many"].is_error


def test_no_names_or_institutions(results):
    for k in ("kw", "sim", "get"):
        bad = [x for x in keys(results[k]) if FORBIDDEN_KEYS.search(x)]
        assert not bad, bad


def test_semantic_search(results):
    if "text" not in results:
        pytest.skip("sentence-transformers is not installed (extra: semantic)")
    ps = results["text"]["projects"]
    assert len(ps) == 10
    assert any(p["award_number"] == "23K28479" for p in ps)
    assert results["text"]["map_search_url"].count("%7C") == 9
