FROM node:24-bookworm-slim AS workbench
WORKDIR /build
COPY web/package*.json web/
RUN npm ci --prefix web
COPY web/ web/
RUN npm run build --prefix web

FROM python:3.11-slim AS dependencies
WORKDIR /app
COPY requirements/base.txt requirements/base.txt
RUN pip install --no-cache-dir -r requirements/base.txt

FROM dependencies AS research-dependencies
COPY requirements/research.txt requirements/research.txt
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir -r requirements/research.txt

FROM dependencies AS demo
COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
COPY --from=workbench /build/src/evidence_rag/static/workbench/ src/evidence_rag/static/workbench/
COPY examples/ examples/
RUN pip install --no-deps . && evidence-rag index examples/corpus.jsonl --output /app/index.json
RUN useradd --create-home --uid 10001 app && mkdir -p /app/work && chown app:app /app/index.json /app/work
USER app
RUN evidence-rag index src/evidence_rag/static/demo/corpus.jsonl --output /app/work/demo-index.json
EXPOSE 8000
CMD ["evidence-rag", "serve", "--index", "/app/index.json", "--host", "0.0.0.0"]

FROM research-dependencies AS research
COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
COPY --from=workbench /build/src/evidence_rag/static/workbench/ src/evidence_rag/static/workbench/
COPY examples/ examples/
RUN pip install --no-deps . && evidence-rag index examples/corpus.jsonl --output /app/index.json
RUN useradd --create-home --uid 10001 app && mkdir -p /app/work && chown app:app /app/index.json /app/work
USER app
EXPOSE 8000
CMD ["evidence-rag", "serve", "--index", "/app/index.json", "--host", "0.0.0.0", "--mode", "flashrag", "--method", "hybrid"]

FROM demo AS public-demo
CMD ["evidence-rag", "serve", "--public-demo", "--index", "/app/work/demo-index.json", "--host", "0.0.0.0"]

FROM demo AS default
