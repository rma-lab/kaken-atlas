# KAKEN-ATLAS — プロジェクト指示

**KAKEN Atlas of Latent Academic Structures**。科研費データに教師なし深層学習を適用し、
既存306小区分に依存しない学術研究の潜在構造を解明し、**新規性・架橋性・成長性**の3指標を開発する。
（JSPS 科研費 基盤研究(C)、令和8〜10年度 / FY2026–2028）

> 開発者向けの技術ノート（公開）は 3 部: `doc/method.md`（方法と可視化の設計）、`doc/web.md`（サイトの実装と運用）、
> `doc/roadmap.md`（R9 以降の設計メモ）。**方針を変えたら該当する方を更新する**。
> このファイルは「守るべき規約・確定事項」を記す。**決定の経緯・調査ログ・個人的文脈**は
> Claude のメモリ（`~/.claude/projects/-Users-takayuki-Projects-kaken-atlas/memory/`）側にある。

## 環境・ツール
- パッケージ／環境管理は **uv**（`pip`/`venv` を直接使わない）。`uv add` / `uv sync` / `uv run` を使う。
- Python は **3.12** にピン（`.python-version`）。理由：GPUクラスタのCUDAホイール安定性。**3.14は使わない。**
- `uv.lock` はコミット、`.venv/` は git 除外。

## 主要な技術決定
- **埋め込みモデル：Ruri v3 310m**（`cl-nagoya/ruri-v3-310m`、768次元、Apache-2.0、最大8192トークン）。
  ModernBERT-Ja ベース。クラスタリング用途では **空プレフィックス（意味エンコード）モード**を使う。
  ※申請書記載の `cl-tohoku/bert-base-japanese-v3` ではなく、性能優先でRuriを採用（申請書の方針より優先）。
- **データ源：KAKEN opensearch API**（`https://kaken.nii.ac.jp/opensearch/`、`format=xml`、`rw=500`、`st` ページング）。
  **appid 必須** → `.env` の `KAKEN_APP_ID`（git 除外）に置く。コードに直書きしない。
- **データ対象範囲：2018年度以降のみ**（小区分306は2018年の審査区分改革で導入。それ以前は比較対象外）。
- **計算環境**：開発＝ローカル Mac（CPU/MPS）、大規模埋め込み＝JAIST HAKUSAN GPU。詳細は `reports/compute-hakusan.md`
  （公開リポジトリから外すため git 管理外の reports/ に置く。2026-09-04）。

## サイトの方針（2026-09-09 決定）
- **研究者名・所属機関は地図サイトに載せない。検索・絞り込み・彩色の対象にもしない。** 配置も色も研究内容（採択時概要）のみ
  （色は 2026-09-11 に大区分 11 色から内容由来の連続色へ変更。公式区分は絞り込みの層としてのみ残す）。
  名前や機関の先入観なしに研究内容で学術を俯瞰してもらうため。個人・機関の情報は KAKEN へのリンク先に委ねる。
  「研究者・機関の層」のような可視化はこの方針と衝突するので原則やらない（自分の文章を地図に置く機能は両立）。
- **公開版は「本来の思想」に沿って作る（2026-09-11）**: 地図が見せるのは人が線を引く前の地形。公式区分名の地名や機関別の絞り込みなど
  人為的な区画を強調する機能・実務者向けの強化は上流の優先事項にしない（フォークや共同開発者に委ねる）。
  地名を付けるなら課題のキーワードなどデータ由来のものを既定にし、公式区分は比較のために切替で重ねる層に留める。

## ディレクトリ・データ規約
- `data/raw/` ＝ 取得した生データ（不変・git 除外）、`data/interim/` ＝ 前処理途中、`data/processed/` ＝ 成果物。
- 秘密情報（appid 等）は `.env`（git 除外）。

## データパイプライン（v2.0＝2026-12-21 に全段を作り直し。v1 の取得・パースは 2026-07-17）
- 取得：`uv run python -m kaken_atlas.fetch`（2018–2026年度・268,844件 → `data/raw/opensearch_2026-12/<年度>/`。2026-12 に全年度を取り直した。
  v1 の地図の元は `data/raw/opensearch/`＝2026-07 取得の 2018–2025年度・238,997件、9.6GB。消さない）。
  取得済みページは自動スキップ（再実行安全）。**注意：`rw` は 20/50/100/200/500 のみ。仕様外の値は API がエラーを返さず黙って0件を返す。**
- パース：`uv run python -m kaken_atlas.parse` → `data/interim/awards.parquet`。
  パース時はフィルタしない（declined 除外・小区分絞り込み等は `status_code`・`shokubun_codes` 列で下流にて）。
  **開始年度 `start_fy` は旧課題番号で補正する（2026-11-16）**: 基金化で付け替えられた継続課題（基盤B 7,707 件ほか計 8,923 件）は
  新番号の別レコードで `periodOfAward` が基金としての期間になるため、`min(periodOfAward 開始年, 旧番号の participate の最初の年)` を取る。
  生の値は `period_start_fy_raw`、旧番号は `old_award_numbers`。同時に親課題 `parent_award`/`parent_title`（学術変革領域）と公式英題 `title_en` も持つ。
  種目×年度の件数が前年の 2 倍を超えると警告（再発防止）。**コーパスの絞り込みは補正後の `start_fy` で行う（v2.0 から）**。
  付け替えられた継続課題は KAKEN 上で 1 レコード（新番号、旧番号は `old_award_numbers`）なので二重には数えない。実際の開始が 2018 年度以前の 28 件は外す。
  v1 では生の開始年度で絞り、英語で応募された 2,098 件の埋め込み text に題名が入っていなかったが、v2.0 の全件再埋め込みで解消した。
- **採択時の研究概要（`abstract_initial`）は2019年度採択分から**しか存在しない。2018年度開始課題は
  成果概要（`abstract_achievement`）のみ → **埋め込みコーパスは2019年度以降に限定（2018年度は除外）**（2026-08決定）。
  （v1 の時点で 2019年度以降の 209,734件中 206,906件（98.7%）に `abstract_initial` あり。）
- コーパス構築：`uv run python -m kaken_atlas.corpus` → `data/processed/corpus.parquet`（**235,398件**、v1 は 206,078件）。
  フィルタ＝2019–2026年度（`--fy-max`、補正後の開始年度）・declined除外・`abstract_initial`あり。`text` 列＝タイトル＋キーワード＋概要の改行連結
  （Ruri v3 は空プレフィックスなので接頭辞なし）。`n_tokens`（Ruri実測）：中央値168・最大661 → 8192超なし。
- 埋め込み（v2.0 は 2026-12-21）：`uv run python -m kaken_atlas.embed` → `data/processed/embeddings.parquet`
  （640MB、L2正規化済み768次元float32、行順は corpus.parquet と同一）。v2.0 は Mac Studio（`ssh morion`、MPS）で全件 27 分。
  モデルと本文が同じなら機種が違っても 1e-7 程度の差で一致する（A40 と MPS で確認）。v1 は HAKUSAN GPU-1/A40 で29分
  （`scripts/hakusan_embed.sh`）。
  **v1 のデータは `data/processed/v1/`・`data/interim/v1/` に退避してある（消さない。旧版サイト `docs/v1/` と HF v1.x の元）。** **Linux の torch は cu128 ビルド固定**（GPUノードのドライバが CUDA 12.9 世代のため。
  `pyproject.toml` の `tool.uv.sources` 参照）。

## 審査区分表・大区分の扱い
- **正典は `data/reference/kubun_table.csv` / `.json`**（階層・名称は公式マスタ由来、`scripts/build_kubun_table.py` で再生成、
  実データ23.9万件と全数照合済み。小区分の「内容の例」は令和4年改正版 `shinsa_kubun_r4.json` 由来で、2018 年初版は `*_2018` 列。2026-09-23）。小区分コードは**5桁ゼロ埋め文字列**で扱う（数値化禁止）。
- 大区分の割り当ては `kaken_atlas/kubun.py` の `load_dai_labels()` に一本化。審査区分の**3階層を解釈**：
  基盤B/C・若手=小区分、基盤A・挑戦的=中区分、基盤S=大区分直接。複数大区分にまたがる場合は「複数」、
  体系外（特別研究員奨励費・スタート支援・新学術・学術変革等）は「区分なし」。
- 大区分11色は**意味順色相環**（重心距離の最短巡回路→OKLCH等間隔。導出は `scripts/plot_map_dai.py` コメント）。
  静的図・アイコン・連続色の色相較正に使う。
- **地図サイトの点の色は内容由来の連続色（弾性リング、2026-09-11 決定）**: `scripts/plot_map_textcolor.py d` でリングを学習
  （`data/interim/elastic_ring_nodes.npz`）→ `scripts/compute_textcolor.py` で色表 `data/processed/textcolor_d.parquet` と
  凡例 `textcolor_legend.json` を生成 → `build_web_map.py`（既定 `POINT_COLOR=text`）が points.bin に同梱。
  埋め込みを更新したらリングから再学習する。彩度の決め方は compute_textcolor.py のコメント参照。

## 可視化パイプライン
- 次元削減：`uv run python -m kaken_atlas.reduce [--n-components 3 | --sphere]` → `data/processed/umap*_nn15_md0.1.parquet`
  （`--sphere` は `output_metric='haversine'` の球面埋め込み。**本番は `--sphere --min-dist 0.0 --spread 0.5`**（v2.0 で 0.3 から変更、ユーザ決定 2026-12-21。0.3 は点のない「海」が面積の 40% を占め、
  研究の空白＝ブルーオーシャンと誤読されやすかった。0.5 で 11%。一様に近づけすぎると面白くない。既定の spread=1.0 だと
  球面の一周 2π に対して広すぎ、点が一様に広がって粗密が消える。2026-09-05 決定）。`umapsphere_*.parquet` に単位球面上の c0,c1,c2 と
  theta/phi。全件で約8分。`build_web_map.py` に渡すと `docs/globe/` の地球儀ビューになる）
  （cosine・seed=42固定。2Dは M3 Air で約2分）。
  **データを足すときの 2D・3D は現行の座標を初期値にする**（`reduce --init <現行の座標 parquet>`。新しい課題は 768 次元での近傍 15 件の平均から始め、
  最適化後に現行の地図へ剛体で重ねる。見え方を保つため。ユーザ決定 2026-12-21）。球面は初期値が効かないので毎回作り直す。手順と実測は doc/method.md §13。
- 静的図：`scripts/plot_map.py`（密度）、`scripts/plot_map_dai.py`（大区分パネル・一覧）→ `reports/figures/*.png`。
  **全図に出所・件数・年度・パラメータの脚注を焼き込む**こと。
- 時系列：`scripts/plot_kde_years.py` → 年度別KDEの図3枚（7パネル・差分マップ・生成AI分布）＋
  偏差動画2本（対全期間平均／対2019累積）。**設計原則**：①レイアウトは全期間一括UMAPで固定
  ②各年度は件数で正規化したシェア密度 ③動画は密度でなく偏差を描く（密度は年々ほぼ不変で動かない）
  ④偏差は**|偏差|>2σのみ着色**（σ=年度内半分割ブートストラップの画素別推定。σ=0.5でも年次揺らぎの
  大半が標本ノイズのため）⑤クロスフェードは演出であり中間状態の推定でない旨を脚注明記。
  差分・偏差の配色は**赤=増加/青=減少**で統一。横長図は左=地図・右=説明/脚注の分離レイアウト。
- インタラクティブ：`scripts/plot_map_interactive.py <座標parquet>` → 自己完結HTML（約135MB）。
  検索・種目フィルタ・なげなわ集計・KAKENリンク等はスクリプト内 POST_SCRIPT（JS）に実装。
- 公開サイトの入口 `docs/index.html` は手書き（明背景・点群ヒーロー `docs/hero.jpg`＝`scripts/make_hero.py`）。
  アイコン（favicon/PWA/apple-touch）は `scripts/make_icon.py`（淡いグラデーションの地に「星座」＝内容色 5 点と線。2026-12-10 決定、羅針盤から変更）。
  SNS プレビュー画像 `docs/ogp.png`（1200×630）は `scripts/make_ogp.py`。og/twitter メタは入口と地図テンプレの両方にある。
- `docs/sw.js`（Service Worker）と `docs/shards/`（3 ビュー共有の詳細データ、課題番号順）は `build_web_map.py` の生成物。
  **手で編集しない**。データを更新したら 3 ビューすべてを再生成してから commit（sw.js のデータ版が最後の生成で確定する）。
- **英語版サイト `docs/en/`（2026-12-03）**: `build_web_map.py` が日本語と同時に生成（UI 文言だけ `scripts/web/i18n_en.json` で置換。課題名・
  キーワード・凡例の特徴語は訳さない）。**テンプレートの日本語の文言を変えたら辞書も直す**（当たらない項目や訳し漏れがあると生成が失敗する）。
  英語の文言に `'` を使わない。詳細は `doc/web.md` §11。
- `reports/` は **git 管理外**（実験ノート扱い。公開物として文脈を整えるまでローカル）。
- `reports/handoff/` は Claude Science での検討結果（git 管理外）。関連する実装の前に該当ノートを読む（入口は最新の `*_overview_for_claude_code.md`）。
- **キーワード地名（2026-09-17、2D と球面。3D には付けない）**: 球面は `scripts/compute_placenames_sphere.py` → `placenames_sphere.json`（フィボナッチ格子、
  閾値は上位 1% 点基準、大きすぎる山域は区画分割、粗い階層は 1,000 件以上）。2D は `scripts/compute_placenames.py`（密度の峰＋密度の谷線で「山域」→ 山域のキーワードの
  集中度で上位 2 語。用語は「峰と山域」、「流域」と呼ばない）→ `data/processed/placenames_2d.json` → `build_web_map.py` が manifest に同梱
  （`PLACENAMES=0` で外せる）。検証図 `scripts/plot_placenames.py`。座標を更新したら再計算する。方法は doc/method.md §12。
  **表示する文言は LLM の名前**（`scripts/name_places_llm.py`）。**v2.0 はローカルの Qwen4-35B-A3B（Mac Studio の mlx_lm.server、`--base-url`、`reasoning_effort` high、
  無料・458 か所で約 5 時間。ユーザ決定 2026-12-21）**。v1 は Claude Opus 5（`.env` の `ANTHROPIC_API_KEY`、約 $20）。出力 `placenames_llm_<map>_L<level>.json` を
  build_web_map.py が読む（無い所はキーワード地名。`PLACENAMES_SOURCE=keywords` で戻す）。山域を再計算したら命名もやり直す。
  失敗分だけ `--retry-errors`。球面の区画 id は山域 id×1000＋番号（×100 だと山域 id と衝突する）。**地名は既定オフ**（2026-09-18 ユーザ決定。
  ツールバーの「地名」ボタン＋初回の案内）。
- **旧版サイト `docs/v1/`（v1.18、2025 年度まで・206,078 件）**: `scripts/make_legacy_v1.py` がタグ v1.18 の docs/ から作った凍結物（Service Worker なし・noindex・
  「旧版」の札つき）。`build_web_map.py` は触らない。入口ページの脚注からリンク。作り直すときは消してからスクリプトを実行。
- UI 変更時は**回帰試験一式を通してから公開**: `cd tests/web && npm install && node run.js`（ヘッドレス Chrome、3 ビュー × PC・
  iPhone 相当、約 2 分。内容は `tests/web/README.md`）。新しい UI を足したらテストも足す。一時的な探索ハーネスは
  セッションの scratchpad（`ptest/`）で良いが、残す価値のある確認は `tests/web/tests/` に移す。詳細は `doc/web.md` §8。
- **2D は `yaxis.scaleanchor` を使わない**（範囲変更のたびに全再計算が走り、点ごとの色配列では 1 回 190ms。縦横比は JS の
  `equalScale` で自前管理。2026-09-11）。
- **性能の問題は推測せず測る**（CDP Profiler で自己時間の上位を見る。ハーネス `ptest/glprofile.js` の流儀）。
- 指標の計算（2026-10-24）: `scripts/compute_indicators.py`（孤立度 d1/dk15、架橋性 構成=近傍の大区分 Rao–Stirling／構造=1−kNN クラスタ係数、成長性=近傍の近年シェア、
  非典型結合=キーワード対共起 z の 10pct、UOT 余剰=年度コホート→過去への不均衡輸送。768 次元と kNN で計算し地図座標は使わない）→ `data/processed/indicators.parquet`、
  中間物 `data/interim/knn50.npz` ほか。`scripts/analyze_indicators.py` が相関・上位重なり・種目別を `reports/indicators/summary.md` と図に出す。POT（`pot`）を使う。
- 補助分析: `scripts/plot_category_contrast.py`（種目群とそれ以外のシェア密度差、|差|>2σ マスク、ピーク周辺の特徴語）、
  `scripts/knn_dist_by_category.py`（768 次元の最近傍距離を種目別に比較。全件の kNN を `data/processed/knn_dist.parquet` に保存）。

## バージョン管理（公開サイト）
- `CHANGELOG.md` に変更を記録し、区切りで **git タグ `vX.Y` ＋ GitHub Release** を切る（2026-09-08 開始、現行 v2.0）。
  Y＝機能追加・UI 変更、X＝地図データ（埋め込み・座標）の更新など根本的な変更。サイト上にバージョン表示は不要（ユーザ方針）。
- 手順: CHANGELOG の Unreleased を版見出しに → commit → `git tag -a vX.Y -m ...` → `git push --tags` →
  `gh release create vX.Y --notes-file <CHANGELOG の該当節>`。

## 発表資料
- Marp 原稿 `reports/slides/*.md` → `npx -y @marp-team/marp-cli <md> --pdf --allow-local-files` で PDF 化。

## HAKUSAN 操作ルール（重要）
1. 操作前に到達性を確認する（VPN＝F5 が必要）。落ちていたら作業を止め、ユーザに再接続を依頼する。
2. ログインノード（hakusan1/2）では軽い読み取りコマンドのみ。計算は必ず SLURM 経由。
3. 実資源を消費するジョブ（GPU／長時間 CPU）は、区分・`--time`・リソース量を提示し**確認後に投入**。テストは短い `--time` で。
4. `salloc` を放置しない（原則 `sbatch`）。`rm`・上書き・`scancel`・クラスタ側の設定変更などの不可逆操作は事前確認。
- 既定の接続は `ssh hakusan`（= hakusan2）。

## 関連プロジェクト
- `~/Projects/research-latent-structure` … 本プロジェクトの前身（再利用可能な実装計画 `docs/PLAN.md` あり）。
- `~/Projects/kaken-summary` … KAKEN XML パースの先行知見（eradCode 同定・declined 除外など）。
