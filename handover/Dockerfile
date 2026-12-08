# Reference image for the prototype (A9): Python 3.13 on linux/arm64, the locked
# dependencies and infer-ci 0.3.0rc1. Running it checks the acceptance cases.
#
#   docker build --platform linux/arm64 -t infer-ci-handover handover/
#   docker run --rm infer-ci-handover            # prints PASS/FAIL per case
#
# INFER_CI is the pip requirement for infer-ci itself; the default is the public tag.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg

ARG INFER_CI="infer-ci @ https://github.com/humblebeeai/infer-ci/archive/refs/tags/v0.3.0rc1.tar.gz"

WORKDIR /handover
COPY requirements.lock .
RUN pip install --no-cache-dir --require-hashes -r requirements.lock \
 && pip install --no-cache-dir --no-deps --no-build-isolation "$INFER_CI"

COPY . .
CMD ["sh", "-c", "python run_config.py --acceptance /tmp/export && python tests/compare.py /tmp/export"]
