FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# System libraries needed for OpenCV / camera buffers on headless edge Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir \
    opencv-python-headless>=4.9.0 \
    numpy>=1.26.0 \
    fastapi>=0.115.0 \
    uvicorn>=0.30.0 \
    mediapipe>=0.10.14

COPY src/ ./src/
COPY web/ ./web/
COPY LICENSE README.md ./

RUN useradd --create-home --shell /bin/bash dms \
    && mkdir -p /app/runs /app/models \
    && chown -R dms:dms /app

USER dms

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3)" || exit 1

CMD ["python3", "src/drowsiness_detector.py", "--serve", "--port", "8000"]
