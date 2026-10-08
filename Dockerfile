FROM python:3.11-slim AS base
WORKDIR /app
COPY requirements/base.txt requirements/base.txt
RUN pip install --no-cache-dir -r requirements/base.txt
COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
COPY examples/ examples/
RUN pip install --no-deps . && evidence-rag index examples/corpus.jsonl --output /app/index.json
RUN useradd --create-home --uid 10001 app && chown app:app /app/index.json
USER app
EXPOSE 8000
CMD ["evidence-rag", "serve", "--index", "/app/index.json", "--host", "0.0.0.0"]

FROM base AS research
USER root
COPY requirements/research.txt requirements/research.txt
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir -r requirements/research.txt
USER app
CMD ["evidence-rag", "serve", "--index", "/app/index.json", "--host", "0.0.0.0", "--mode", "flashrag", "--method", "hybrid"]

FROM base AS demo
