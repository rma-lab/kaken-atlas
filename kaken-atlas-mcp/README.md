# kaken-atlas-mcp

[KAKEN-ATLAS](https://rma-lab.github.io/kaken-atlas/) を AI アシスタントから使うための MCP サーバ（読み取り専用、手元で動く版）。
科研費の採択課題 235,398 件（2019〜2026 年度開始）を、研究内容の近さで探せる。

An MCP server that lets AI assistants search and explore 235,398 Japanese research grants (KAKENHI) by content.
It runs on your own computer and reads only the public dataset
[`rma-lab/kaken-atlas-embeddings`](https://huggingface.co/datasets/rma-lab/kaken-atlas-embeddings).

地図（人の目）と AI は二つの入口で、土台は同じ。どのツールの結果にも、その課題を地図の上で開く URL（`map_url`）が付く。
AI が挙げた課題を、自分の目で周辺ごと確かめられる。

## ツール

| ツール | すること | モデル |
|---|---|---|
| `search_keywords` | 題名・キーワード・公式英題に語を含む課題。書き方は地図の検索欄と同じ（空白で AND、`OR` または `\|` で OR、`-語` で除外、`"…"` で句。正規表現は受けない）。総数・開始年度別の件数と、**同じ検索を地図で開くリンク `map_search_url`**（該当だけが色つきで残る）も返す | 不要 |
| `find_similar` | 課題番号を渡すと、研究内容が近い課題（768 次元の全数探索） | 不要 |
| `get_project` | 1 課題の詳細。旧課題番号（基金化で付け替えられた番号）でも引ける | 不要 |
| `search_by_text` | 自由な文章や貼り付けた概要に、意味の近い課題。追加依存 `semantic` を入れたときだけ現れる | Ruri v3 310m を手元で実行 |

絞り込みは開始年度（`fy_from`・`fy_to`）と研究種目（`category`、部分一致）。件数は 1 回 50 件まで。

**返さないもの**: 研究者名・所属機関・配分額・概要本文。材料の公開データセットに含まれていないので、構造的に返せない。
リクエストのたびに KAKEN へ取りに行くこともしない。これらは各課題の `kaken_url` の先にある（[サイトの方針](../CLAUDE.md)）。

地名（`map_neighbourhood`。一覧では細かい山域の名前だけ、`get_project` では広い山域の名前も添える）は、地図サイトが表示している名前（2D の峰と山域に LLM が付けたもの）と同じ。周辺の課題群の呼び名であって、
その課題の説明でも公式の区分でもない。

## 使い方

初回はデータ（約 700 MB）を Hugging Face から取得し、`~/.cache/kaken-atlas-mcp/` に行列を作る（実測で約 100 秒）。
AI から最初に呼ぶ前に済ませておくとよい。

```bash
uv run kaken-atlas-mcp --prefetch
```

Claude Code に足す（このフォルダで）:

```bash
claude mcp add kaken-atlas -- uv run --directory "$PWD" kaken-atlas-mcp
```

意味検索も使う場合（torch と sentence-transformers が入る。モデル約 1.3 GB）:

```bash
claude mcp add kaken-atlas -- uv run --directory "$PWD" --extra semantic kaken-atlas-mcp
```

Claude Desktop は `claude_desktop_config.json` の `mcpServers` に同じコマンドを書く
（`"command": "uv", "args": ["run", "--directory", "<このフォルダの絶対パス>", "kaken-atlas-mcp"]`）。

環境変数:

| 変数 | 意味 |
|---|---|
| `KAKEN_ATLAS_DATA_DIR` | データセットのフォルダを直接指す（取得しない。開発用） |
| `KAKEN_ATLAS_REVISION` | データセットの版（既定 `v2.0`）。同梱の地名は v2.0 用 |
| `KAKEN_ATLAS_CACHE` | 行列の置き場（既定 `~/.cache`） |
| `KAKEN_ATLAS_DEVICE` | 意味検索のモデルを動かす装置（既定 `cpu`。Mac なら `mps` も可） |

## 試験

```bash
KAKEN_ATLAS_DATA_DIR=../data/processed/hf/kaken-atlas-embeddings uv run pytest
```

サーバを実際のプロセスとして起動し、MCP のクライアントから各ツールを呼ぶ（7 項目。`semantic` を入れていなければ意味検索は飛ばす）。
出力の項目名に研究者・機関に当たるものが無いことも確かめる。

## 実測（2026-12-23、MacBook Air M3・24 GB）

設計の前提にした数字。取り方は `../scripts/bench_query_embed.py`。

| 項目 | 値 |
|---|---|
| 問い合わせ文の埋め込み（Ruri v3 310m、CPU 2 スレッド） | 7 トークン 45 ms、300 トークン 183 ms |
| 同、MPS | 20 ms、92 ms |
| モデルの読み込み（2 回目以降） | 約 3 秒。サーバ経由の最初の 1 回は約 9 秒 |
| 全数探索（235,398 × 768、行列・ベクトル積） | 11 ms。上位 50 件の取り出し 1 ms |
| 字句検索（23.5 万件を走査） | 1 語あたり約 30 ms |
| 起動後の最初の呼び出し（メタデータの読み込み） | 約 1 秒 |
| 常駐メモリ | モデルなしで約 1.8 GB（うち行列 0.7 GB はメモリマップ）、モデル込みで約 3 GB |
| float16 にした行列での上位 11 件の重なり | 平均 0.9955 |

問い合わせの接頭辞: 500 課題について、題名だけ・キーワードだけを問い合わせにして、その課題自身が何位に来るかを比べた。

| 問い合わせ | 接頭辞 | 1 位 | 10 位以内 | MRR |
|---|---|---|---|---|
| 題名 | 空 | 0.990 | 1.000 | 0.995 |
| 題名 | `検索クエリ: ` | 0.994 | 1.000 | 0.997 |
| キーワード | 空 | 0.888 | 0.974 | 0.923 |
| キーワード | `検索クエリ: ` | 0.902 | 0.974 | 0.931 |

差はわずかなので、コーパスと同じ空の接頭辞を使う。正解のある代理評価であり、検索の品質そのものの評価ではない。

クラウドの 2 vCPU での値はまだ測っていない（Apple の M3 は一般的なクラウドの vCPU よりかなり速い）。

## 作り直しが要るとき

- データセットの版を上げたら `store.py` の既定の版と、同梱の地名を更新する: `uv run python tools/build_placenames.py`
  （リポジトリの `data/processed/placenames_llm_2d_L*.json` を読む）。
- 使っているライブラリは公式の Python SDK `mcp` 2.x（クラスは `MCPServer`）。`mcp<2` 向けの古い例（`FastMCP`）とは API が違う。
