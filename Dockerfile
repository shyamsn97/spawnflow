# Sandbox image for spawnflow's DockerBashRunner.
#
# Build:
#   docker build -t spawnflow:local .
#
# Use:
#   from spawnflow import DockerBashRunner, Flow
#   flow = Flow(profiles=..., runner=DockerBashRunner("spawnflow:local"))

FROM python:3.12.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /opt/spawnflow
COPY pyproject.toml README.md ./
COPY spawnflow ./spawnflow
RUN pip install .

RUN groupadd --gid 1000 spawnflow \
    && useradd --uid 1000 --gid 1000 --create-home spawnflow

# DockerBashRunner bind-mounts the host workspace at /workspace.
WORKDIR /workspace
USER 1000:1000

CMD ["bash"]
