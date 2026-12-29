# syntax=docker/dockerfile:1.7
ARG RELAX_DEV_IMAGE
FROM ${RELAX_DEV_IMAGE}

RUN --mount=type=bind,target=/tmp/specforge \
    bash /tmp/specforge/install_specforge.sh /opt/relax/specforge-checks && \
    python -m pip check
