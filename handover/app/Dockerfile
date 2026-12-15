# Prototype evaluation dashboard: Python 3.13 on linux/arm64 (Docker Desktop on an
# Apple Silicon Mac), the locked dependencies and infer-ci 0.3.0rc1.
# Build from the handover folder, so the image holds config.yaml, run_config.py and the tests:
#
#   docker build --platform linux/arm64 -f handover/app/Dockerfile -t infer-dashboard handover/
#   docker run --rm -p 8000:8000 infer-dashboard           # open http://localhost:8000
#   docker run --rm infer-dashboard check                  # acceptance check: 13 of 13
#
# Or: docker compose -f handover/app/compose.yaml up --build
# Base image pinned by digest (python:3.13-slim, multi-platform index, 2026-12-12).
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

# The #sha256 fragment makes pip check the tag tarball, like the hashes in the lock files.
ARG INFER_CI="infer-ci @ https://github.com/humblebeeai/infer-ci/archive/refs/tags/v0.3.0rc1.tar.gz#sha256=151075cbf6fbb0cec237f862932fae343baae80f9e5ec3bfc5ea37ab1e2e1ab9"

WORKDIR /handover
COPY requirements.lock ./requirements.lock
COPY app/requirements.lock ./app/requirements.lock
RUN pip install --no-cache-dir --require-hashes -r requirements.lock -r app/requirements.lock \
 && pip install --no-cache-dir --no-deps --no-build-isolation "$INFER_CI"

COPY . .
RUN useradd --uid 10001 --no-create-home app && chmod +x app/entrypoint.sh
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/', timeout=4)"
ENTRYPOINT ["app/entrypoint.sh"]
CMD ["serve"]
