# kaken-atlas-mcp

[KAKEN-ATLAS](https://rma-lab.github.io/kaken-atlas/) を AI アシスタントから使うための MCP サーバ（読み取り専用）。手元で動かす（stdio）ことも、URL 1 つの公開サーバ（HTTP）として動かすこともできる。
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

## 会話の中の小さな地図（MCP Apps）

対応しているクライアント（claude.ai と Claude Desktop で確認）では、検索結果が会話の中の小さな地図にも描かれる。
公式の拡張 MCP Apps（`io.modelcontextprotocol/ui`）を使い、4 つのツールに 1 枚の画面 `ui://kaken-atlas/map.html` を
ひも付けてある。対応していないクライアントには、これまでどおり文章の結果だけが届く。

- **下地**: 全課題を 256×239 の格子に落とした 1 枚の画像（色＝内容由来の色の平均、不透明度＝件数の平方根、92 KB）。
  `tools/build_backdrop.py` が作り、画面の HTML に埋め込む。画面は外へ何も取りに行かない（既定の CSP のまま動く）。
- **点**: 一覧の課題は大きな点（色は下地から拾う）。字句検索では、当たった全件を小さな点で重ねる（3,000 件を超えたら
  等間隔に間引く）。ホバーで課題名、クリックで題名・年度・キーワード・付近の地名と、地図サイト・KAKEN へのリンク。
  「結果に寄る／全体を見る」で拡大を切り替える。
- **位置の渡し方**: 各課題の結果に `map_xy`（下地の範囲を 0〜1000 に直した整数 2 つ）を足した。これはモデルにも見える
  （課題 1 件あたり十数トークン）。当たった全件の位置は、画面だけが呼ぶツール `map_points`（`visibility: ["app"]`）で
  取るので、モデルの文脈には入らない。課題の中身は返さない。
- **画面側の通信**: SDK を読み込まず、`postMessage` の JSON-RPC を直接書いている（`ui/initialize` →
  `ui/notifications/initialized`、`ui/notifications/tool-input`・`tool-result` を受け、`ui/notifications/size-changed`・
  `ui/open-link`・`tools/call` を送る）。

claude.ai で試してわかったこと（2026-12-27）:

- **画面の場所は新旧 2 通りで書く**。Python の SDK（`mcp` 2.4.1 の `Apps`）はツールの `_meta.ui.resourceUri` だけを出すが、
  それだけでは claude.ai が画面を取りに来なかった。古い書き方の `_meta["ui/resourceUri"]` も並べたら表示された
  （公式の TypeScript のヘルパーは両方を書く）。
- サインインなしのカスタムコネクタでも表示され、画面からの `tools/call` も通る。枠の幅は PC で約 735 px。
- ツール一覧は claude.ai 側に控えがあり、サーバを更新したあとはページの再読み込みで新しくなった。
- 会話を開き直すたびに、画面の HTML（約 144 KB）と位置が取り直される。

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
| `KAKEN_ATLAS_MATRIX` | 埋め込み行列の持ち方。`f32`（既定、723 MB、探索 11 ms）か `f16`（362 MB、探索 35 ms。x86 では 1 秒を超えるので使わない） |

## HTTP で動かす（公開用の入口）

```bash
uv run kaken-atlas-mcp --http
```

`http://127.0.0.1:8000/mcp` で待ち受ける（Streamable HTTP、ステートレス、認証なし、応答は JSON）。`/health` は稼働確認。
2026-07-28 版の MCP と、それ以前の版（`initialize` から始める手順）の両方に答える。Claude Code から試すなら
`claude mcp add --transport http kaken-atlas-http http://127.0.0.1:8000/mcp`。

認証を付けない代わりに、入口で次を守る（`src/kaken_atlas_mcp/http.py`）。

| 守り | 既定 | 変えるには |
|---|---|---|
| ツール呼び出しの回数（送信元ごと） | 毎分 60 回。超えたら「待って再試行」のツールエラー | `KAKEN_ATLAS_RATE_PER_MINUTE`（0 で無効） |
| 同時に処理するツール呼び出し | 10。超えたら「混んでいる」のツールエラー | `KAKEN_ATLAS_MAX_CONCURRENT` |
| 本文の大きさ | 64 KB（超えたら 413） | — |
| Host の検証 | localhost だけ（それ以外は 421） | `KAKEN_ATLAS_ALLOWED_HOSTS`（カンマ区切り。`*` で検証しない） |
| Origin の検証 | Origin の無い要求は通す。あれば localhost だけ（それ以外は 403） | `KAKEN_ATLAS_ALLOWED_ORIGINS` |
| 送信元の見方 | 接続元そのもの | `KAKEN_ATLAS_TRUSTED_PROXIES`（前段のプロキシの数。`X-Forwarded-For` の右からその番目を取る） |

回数と同時実行の状態はプロセスの中だけにあるので、インスタンスは 1 つで動かす前提。claude.ai などからの呼び出しは
提供元の共有アドレスからまとめて届くため、送信元ごとの上限は緩めにし、同時実行数と合わせて抑える。

**ログ**: ツール呼び出し 1 回につき 1 行を標準エラーに出す。残すのは時刻・ツール名・所要時間・返した件数・入力の文字数・
切り詰めた送信元（IPv4 は /24、IPv6 は /48）だけで、**問い合わせ文や課題番号は残さない**。

```json
{"t":"2026-12-25T11:45:30Z","tool":"search_keywords","input_chars":6,"from":"203.0.113.0/24","status":"ok","ms":49,"n":1,"total":36}
```

### コンテナ

`Dockerfile` は意味検索なしの公開版を作る。データ（v2.0 のメタデータと float32 の行列、計 約 760 MB）をイメージに焼き込むので、
起動時に外へ取りに行くものは無い。設定は Cloud Run 向け（送信元は `X-Forwarded-For` の末尾、Host は見ない）。

```bash
docker build -t kaken-atlas-mcp .
```

Cloud Run へは、このフォルダから次のように出す（Cloud Build がこの `Dockerfile` でビルドする。`.gcloudignore` が
`.venv` などを送らないようにしている）。回数制限の状態がプロセスの中にあるので、最大インスタンス数は 1。

```bash
gcloud run deploy kaken-atlas-mcp --source . --project <プロジェクト ID> --region asia-northeast1 \
  --allow-unauthenticated --cpu 1 --memory 2Gi --min-instances 0 --max-instances 1 --concurrency 10 --timeout 30
```

### Cloud Run での実測（2026-12-27、東京、1 vCPU・2 GiB、個人のテスト用プロジェクト）

| 項目 | 値 |
|---|---|
| 起動（インスタンスの開始から受付開始まで） | 約 17 秒（メタデータ 4〜5 秒、行列の先読み 9〜10 秒 ≈ 80 MB/秒、ほか）。先読みをしなければ約 9 秒 |
| 止まった状態（15 分ほど使われないと止まる）からの最初の呼び出し | 16.2 秒。その次からは通常の速さ |
| 1 件取得 | 1〜3 ms（サーバ側の処理時間。以下同じ） |
| 字句検索 | 1〜2 語で 115〜160 ms、OR 3 語で 400〜520 ms（M3 の 4〜5 倍） |
| 近い課題（float32 の行列） | 83〜251 ms。起動後の最初の 1 回も 0.15 秒（起動時に先読みするため） |
| 先読みをしない場合 | 起動後の最初の「近い課題」が 10〜12 秒（そこで初めて行列のファイル全体を読む） |
| 試して捨てた方法 | 裏のスレッドでの先読み（効かない。Cloud Run は起動中と要求の処理中しか CPU を割り当てない）、行列を丸ごとメモリに読む（メモリが 2 GiB の 99.8% に達した。ファイルの読み込みと写しで二重に数えられる） |
| 近い課題（float16 の行列） | 約 1,200 ms。x86 では float16 → float32 の変換が遅い。コンテナでは float32 を使う |
| メモリ | メモリマップの float32 で 2 GiB の 66〜67%（約 1.4 GiB） |
| 12 件を同時に投げる | 全体 4.3 秒（字句検索は 1 つずつ進む）。エラーなし |
| 送信元 | `X-Forwarded-For` の末尾が Google の記録した接続元と一致。利用者が付けた値は無視される |
| claude.ai のカスタムコネクタ（サインインなし） | つながる。字句検索 1 回が 292〜377 ms。送信元は Anthropic 側のアドレス（`160.79.106.0/24`）にまとまるので、回数制限は claude.ai の全利用者の合計にかかる |
| 変更通知の待ち受け（`subscriptions/listen`） | SDK の既定では「変更通知あり」と名乗り、claude.ai が検索のたびに待ち受けを 3 回開いて、それぞれタイムアウト（30 秒）まで接続を持ち続けた（1 回の検索で課金対象が約 90 秒）。`MCPServer(subscriptions=False)` にしてからは出ない |

## 試験

```bash
KAKEN_ATLAS_DATA_DIR=../data/processed/hf/kaken-atlas-embeddings uv run pytest
```

サーバを実際のプロセスとして起動し、MCP のクライアントから各ツールを呼ぶ（stdio 9 項目、HTTP 6 項目。`semantic` を
入れていなければ意味検索は飛ばす）。出力の項目名に研究者・機関に当たるものが無いこと、HTTP では許可外の Origin・Host・
大きすぎる本文を断ること、回数制限がツールエラーで返ること、ログに問い合わせ文が残らないことも確かめる。
小さな地図は、ツールへのひも付け・画面が外部を参照しないこと・位置の範囲と間引きを見る。画面の見た目と操作は
自動の試験に入っていない（Claude の代わりにホスト役をするページをヘッドレス Chrome で開いて確かめた）。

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
| 常駐メモリ（2026-12-23） | モデルなしで約 1.8 GB（うち行列 0.7 GB はメモリマップ）、モデル込みで約 3 GB |
| 同、メタデータの持ち方を見直した後（2026-12-25） | メタデータ読み込み後 1,050 → 826 MB |
| 公開版の構成（HTTP、モデルなし、float16） | 起動直後 818 MB、負荷をかけた後 1,042 MB。起動から応答まで約 2 秒 |
| 同、HTTP 越しの応答（中央値） | 字句検索 32〜92 ms（OR 3 語で 92 ms）、近い課題 19 ms、1 件取得 1 ms |
| float16 の行列の全数探索（小分けに float32 へ直して掛ける） | 35 ms |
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
- 2D の座標か色を更新したら、小さな地図の下地も作り直す: `uv run python tools/build_backdrop.py`
  （`data/map_backdrop.png` と、座標の範囲を書いた `map_backdrop.json`。サーバはこの範囲で `map_xy` を作る）。
- 使っているライブラリは公式の Python SDK `mcp` 2.x（クラスは `MCPServer`）。`mcp<2` 向けの古い例（`FastMCP`）とは API が違う。
