FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY allocate ./allocate
COPY scripts ./scripts
COPY artifacts ./artifacts
COPY docs ./docs

RUN useradd --create-home --uid 10001 allocate && chown -R allocate:allocate /app
USER allocate

EXPOSE 8000
CMD ["python", "scripts/play.py"]
