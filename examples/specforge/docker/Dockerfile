# syntax=docker/dockerfile:1
ARG RELAX_IMAGE
FROM ${RELAX_IMAGE}
ARG SPECFORGE_COMMIT=e8b4ea768128ab7e992de44adeec1377318b4fed
RUN --mount=type=bind,source=examples/specforge/docker/install.sh,target=/tmp/install.sh \
    --mount=type=bind,source=examples/specforge/docker/e8b4ea7.patch,target=/tmp/specforge.patch \
    bash /tmp/install.sh /tmp/specforge.patch /opt/relax
COPY examples/specforge/docker/check_gpu.py /opt/relax/check_dspark_gpu.py
COPY relax /opt/relax/relax
COPY examples/__init__.py /opt/relax/examples/__init__.py
COPY examples/specforge /opt/relax/examples/specforge
ENV PYTHONPATH=/opt/relax:${PYTHONPATH}
RUN python -m examples.specforge.train --help > /dev/null
RUN --mount=type=bind,source=tests/cpu/examples/specforge,target=/opt/relax/tests/cpu/examples/specforge \
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider \
      --asyncio-mode=auto /opt/relax/tests/cpu/examples/specforge
