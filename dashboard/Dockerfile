# Docker Hub's official image through CERN's proxy cache: Docker Hub allows an
# address only a few anonymous pulls an hour, which a runner can use up.
FROM registry.cern.ch/docker.io/library/python:3.13-slim

WORKDIR /app

# setuptools-scm requires git tags; pretend a version so it works without .git
ENV SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0

# Install k4bench package (provides the analysis loader)
COPY pyproject.toml README.md ./
COPY k4bench/ ./k4bench/
RUN pip install --no-cache-dir .

# Install dashboard dependencies
COPY dashboard/requirements.txt ./dashboard/requirements.txt
RUN pip install --no-cache-dir -r dashboard/requirements.txt

# Copy dashboard source last (most likely to change)
COPY dashboard/ ./dashboard/

# OpenShift runs containers with arbitrary UIDs; ensure group-writable dirs
RUN mkdir -p /tmp/.streamlit && chmod -R g+rwX /tmp /app
ENV HOME=/tmp

WORKDIR /app/dashboard
EXPOSE 8080

# server.py serves app.py together with the chat's own routes.
CMD ["streamlit", "run", "server.py", \
     "--server.port=8080", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
