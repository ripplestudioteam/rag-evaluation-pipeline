# Runnable image of the RAG evaluation pipeline.
#
# The image bundles the CPU dependencies (including the local-model runtime) so
# `ingest`, `query`, `evaluate`, and `compare` all work out of the box. Models and
# the corpus are fetched at runtime rather than baked in, keeping the image to its
# code and libraries. Point it at a Postgres+pgvector instance via the RAGEVAL_PG_*
# environment variables (see docker-compose.yml / .env.example).
FROM python:3.11-slim

# libgomp1 is required by the torch CPU runtime; everything else is cleaned up to
# keep the image small.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app
COPY . .

# Install the CPU-only build of torch first (far smaller than the default CUDA
# build), then the package with its local-model extra. torch is already satisfied
# by the first step, so the second does not pull a CUDA wheel.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install ".[local]"

# Default to the CLI help; override the command to run a stage, for example:
#   docker run --rm ghcr.io/ripplestudioteam/rag-evaluation-pipeline ingest
ENTRYPOINT ["rageval"]
CMD ["--help"]
