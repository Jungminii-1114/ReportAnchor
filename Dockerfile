FROM node:20-slim AS frontend
WORKDIR /app/prototype/frontend
COPY prototype/frontend/ ./
RUN npm ci && npm run build

FROM python:3.13-slim
WORKDIR /app

# PyMuPDF uses the language data directly for scanned pages.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libstdc++6 libgomp1 tesseract-ocr-kor tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

# Let pip evaluate platform markers and install only the runtime dependency tree.
COPY pyproject.toml uv.lock ./
RUN python - <<'PY'
from pathlib import Path
import tomllib

project = tomllib.loads(Path("pyproject.toml").read_text())
packages = tomllib.loads(Path("uv.lock").read_text())["package"]
Path("/tmp/runtime.txt").write_text("\n".join(project["project"]["dependencies"]))
pins = [f"{pkg['name']}=={pkg['version']}" for pkg in packages if "registry" in pkg["source"]]
Path("/tmp/constraints.txt").write_text("\n".join(pins))
PY
RUN python -m pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/runtime.txt --group rag --group api \
    && rm /tmp/constraints.txt /tmp/runtime.txt

COPY rag/ ./rag/
COPY pdf_extract.py rag_data.py ./
COPY scripts/run_rag_demo.py scripts/ingest_uploaded_pdf.py scripts/render_rag_preview.py ./scripts/
COPY prototype/backend/ ./prototype/backend/
COPY --from=frontend /app/prototype/frontend/dist ./prototype/frontend/dist

RUN useradd --create-home --user-group reportanchor \
    && install -d -o reportanchor -g reportanchor /data
ENV PYTHONPATH=/app:/app/prototype/backend \
    REPORTANCHOR_PORT=8765 \
    REPORTANCHOR_DATA_DIR=/data \
    REPORTANCHOR_OCR_TESSDATA=/usr/share/tesseract-ocr/5/tessdata \
    REPORTANCHOR_ALLOW_CLOUD=0 \
    REPORTANCHOR_RETRIEVAL_MODE=bm25 \
    REPORTANCHOR_PLUGIN_CHUNK_GRAPH=1 \
    REPORTANCHOR_ALLOWED_OLLAMA_HOSTS=http://host.docker.internal:11434 \
    REPORTANCHOR_EMBED_BASE_URL=http://host.docker.internal:11434

USER reportanchor
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/health', timeout=3).close()"]

# The desktop launcher binds to loopback. Keep the container listener independent of the browser port.
CMD ["python", "-m", "uvicorn", "reportanchor.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8765"]
