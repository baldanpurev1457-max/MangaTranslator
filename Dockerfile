FROM python:3.11-slim

# Optional build-only override for networks with an intercepting package proxy.
# Leave empty in normal production builds.
ARG PIP_TRUSTED_HOST=""

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    OPENBLAS_NUM_THREADS=4 \
    OMP_NUM_THREADS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
    git libgl1 libglib2.0-0 libgomp1 fonts-noto-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY . .

RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && while IFS= read -r req; do \
         case "$req" in ""|\#*) continue ;; esac; \
         python -m pip install "$req"; \
       done < requirements-cpu.txt \
    && python -m pip install --no-deps "ultralytics>=8.3.94" \
    && mkdir -p /app/fonts/NotoSans \
    && cp /usr/share/fonts/truetype/noto/NotoSans-Regular.ttf /app/fonts/NotoSans/ \
    && cp /usr/share/fonts/truetype/noto/NotoSans-Bold.ttf /app/fonts/NotoSans/

EXPOSE 7860

CMD ["python", "app.py", "--cpu", "--port", "7860", "--hf-cache"]
