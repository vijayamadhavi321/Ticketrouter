# Serving image: FastAPI + trained LLM-Prop T5-encoder model in models/.
# Train first (`dvc repro`) before building this image.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false

COPY requirements-serve.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.3" \
    && pip install --no-cache-dir -r requirements-serve.txt

COPY src/__init__.py src/features.py src/model.py src/predictor.py src/
COPY app/ app/
COPY models/ models/

# Runs as non-root user 1000. Supports $PORT (default 7860 for HF Spaces / CI, $PORT on Render).
RUN useradd -m -u 1000 user && mkdir -p logs && chown -R user /app
USER user
EXPOSE 7860
HEALTHCHECK CMD python -c "import os,urllib.request;urllib.request.urlopen(f'http://localhost:{os.getenv(\"PORT\",\"7860\")}/health')"
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
