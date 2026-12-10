# AI Studio container. Runs as a non-root user. Code is read-only; runs and data live on a volume.
# Build: docker build -t aistudio .
# Run:   docker run --rm -v "$PWD/work:/work" aistudio aistudio --help
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN useradd --create-home --uid 10001 aistudio

WORKDIR /app
COPY requirements.lock pyproject.toml README.md LICENSE ./
COPY aistudio ./aistudio
RUN pip install --no-cache-dir -r requirements.lock \
 && pip install --no-cache-dir --no-deps . \
 && chmod -R a-w /app

USER aistudio
WORKDIR /work
VOLUME ["/work"]
# Network calls stay off by default; the image adds no network setting of its own.
ENTRYPOINT ["aistudio"]
CMD ["--help"]
