# syntax=docker/dockerfile:1.7
# Build context: repository root. Published docker/Dockerfile.cu13 `relax`
# target, GPU_ARCH=hopper, built with the current dependency patches.
# build.sh requires an immutable digest; image.py checks the TransferQueue build.
ARG TRAIN_IMAGE
FROM ${TRAIN_IMAGE} AS harbor

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Build inputs are mounted without retaining wheelhouses, archives or temporary
# installers in layers. Relax source is supplied only at deployment.
RUN --mount=type=bind,from=harbor_assets,source=harbor-wheelhouse-0.24.0,target=/tmp/harbor-assets/harbor-wheelhouse-0.24.0 \
    --mount=type=bind,from=harbor_assets,source=claude-code-runtime-2.1.308-srt-0.0.77.tar.gz,target=/tmp/harbor-assets/claude-code-runtime-2.1.308-srt-0.0.77.tar.gz \
    --mount=type=bind,source=examples/claude_code_harbor/docker/image.py,target=/tmp/harbor-image.py \
    --mount=type=bind,source=examples/claude_code_harbor/docker/assets.lock.json,target=/tmp/harbor-assets.lock.json \
    --mount=type=bind,source=examples/claude_code_harbor/sandbox-runtime-0.0.77-apptainer.patch,target=/tmp/harbor-srt.patch \
    --mount=type=bind,source=docker/patch/transferqueue/9784ad0-assignment-transform.patch,target=/tmp/harbor-tq.patch \
    python3 /tmp/harbor-image.py install --assets /tmp/harbor-assets \
        --lock /tmp/harbor-assets.lock.json --patch /tmp/harbor-srt.patch \
        --tq-patch /tmp/harbor-tq.patch

ENV RELAX=/root/Relax \
    MEGATRON=/root/Megatron-LM \
    PYTHONPATH=/root/Relax:/root/Megatron-LM \
    HARBOR_PYTHON=/root/harbor/venv/bin/python \
    HARBOR_RUNTIME_ROOT=/root/harbor/runtime \
    HARBOR_SIF_CACHE_ROOT=/data/temp/claude-code-harbor \
    HARBOR_USER_NS_MIN=65536 \
    HARBOR_SET_USER_NS=1 \
    MODEL_DIR=/models \
    DATA_DIR=/datasets/harbor-materialized \
    SAVE_DIR=/checkpoints \
    LITELLM_LOCAL_MODEL_COST_MAP=True \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Relax source and launch scripts come from the shared checkout at deployment.
# /root/Relax, models, datasets and outputs are linked before Ray starts.
WORKDIR /root
ARG RELAX_REVISION=unknown
LABEL org.opencontainers.image.revision=${RELAX_REVISION} \
      io.relax.harbor.gpu-arch=hopper
RUN mkdir -p /datasets /logs

# A desired value is recorded in /etc/sysctl.d, but no host sysctl is changed
# during build. start.sh checks/applies the minimum at runtime on every node.
CMD ["/bin/bash"]
