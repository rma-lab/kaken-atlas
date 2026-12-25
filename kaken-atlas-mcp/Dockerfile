# KAKEN-ATLAS の MCP サーバ・公開版（Streamable HTTP、認証なし、意味検索のモデルなし）。
# データ（公開データセット v2.0 のメタデータと、float16 にした埋め込み行列）はイメージに焼き込む。
# 起動時に外へ取りに行くものは無い。
#
#   docker build -t kaken-atlas-mcp .
#   docker run --rm -p 8080:8080 -e PORT=8080 kaken-atlas-mcp
FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_CACHE=1 PYTHONUNBUFFERED=1

# 依存（意味検索の追加依存 semantic は入れない → search_by_text は現れない）
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

# データ。Hugging Face から取得して行列を作り、メタデータだけを残す（元の parquet 640 MB は捨てる）
ENV KAKEN_ATLAS_REVISION=v2.0 KAKEN_ATLAS_MATRIX=f16 KAKEN_ATLAS_CACHE=/app/cache
RUN HF_HOME=/tmp/hf .venv/bin/python -c "\
import shutil; from kaken_atlas_mcp.store import Store, dataset_dir; \
s = Store(); print(s.n, s.X.shape, s.X.dtype); \
shutil.copytree(dataset_dir(['metadata/*']) / 'metadata', '/app/data/metadata')" \
    && rm -rf /tmp/hf
ENV KAKEN_ATLAS_DATA_DIR=/app/data

# Cloud Run 向けの設定: 送信元は X-Forwarded-For の末尾（前段が足した値）で見る。Host は前段がホスト名で
# 振り分けるので見ない。Origin の付いた要求（ブラウザから）は許可した出所だけ通す（既定は localhost のみ。
# 足すなら KAKEN_ATLAS_ALLOWED_ORIGINS）。
ENV KAKEN_ATLAS_TRUSTED_PROXIES=1 KAKEN_ATLAS_ALLOWED_HOSTS=* \
    KAKEN_ATLAS_RATE_PER_MINUTE=60 KAKEN_ATLAS_MAX_CONCURRENT=10

RUN useradd --uid 10001 --no-create-home app
USER app
EXPOSE 8080
CMD ["/app/.venv/bin/kaken-atlas-mcp", "--http", "--host", "0.0.0.0"]
