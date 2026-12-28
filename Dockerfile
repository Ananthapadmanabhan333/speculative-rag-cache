FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY speculative_rag ./speculative_rag
COPY benchmarks ./benchmarks
COPY tests ./tests
COPY README.md ./

RUN pip install --no-cache-dir .[dev]

EXPOSE 8080

CMD ["python", "benchmarks/run_benchmark.py", "--iterations", "100"]
