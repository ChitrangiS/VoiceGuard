# Pinned base image tag (add @sha256:<digest> once verified with `docker pull`).
FROM python:3.12.7-slim-bookworm AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

# Test image: runtime deps + pytest/hypothesis/ruff/mypy, runs the full suite.
FROM base AS test
COPY requirements-dev.txt .
RUN pip install -r requirements-dev.txt
COPY . .
CMD ["pytest"]

# Runtime image: non-root, no test tooling.
FROM base AS runtime
RUN useradd --create-home --uid 10001 voiceguard \
    && mkdir -p /app/data && chown voiceguard /app/data
COPY --chown=voiceguard src ./src
COPY --chown=voiceguard policies ./policies
USER voiceguard
# Train the ML artifact at BUILD time (deterministic: same seed, data and library versions give
# the same model id) so `docker run` does not pay for training inside the 3-minute budget.
RUN python -m voiceguard train-model
CMD ["python", "-m", "voiceguard", "run-sample"]
