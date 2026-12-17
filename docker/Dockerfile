# syntax=docker/dockerfile:1.7
ARG HTTP_PROXY
ARG HTTPS_PROXY
ARG NO_PROXY
ARG BASE_IMAGE=ghcr.io/redai-studio/relaxrl:sglang-v1.0.0-cu129
ARG TRAIN_IMAGE=train
ARG HYBRID_EP_COMMIT=eb9cee7de5a24193bf09500668d3a619d3d3f3fb
ARG MOONCAKE_COMMIT=df4fa10146799029ee4bbc30a12eb7dac7e82afb
FROM ${BASE_IMAGE} as base

ENV NVIDIA_PYTORCH_VERSION=25.06 \
    PYTORCH_BUILD_VERSION=2.13.0 \
    TARGETARCH=amd64 \
    PYVER=3.12 \
    PYSFX=3 \
    L4T=0 \
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
    TZ=Asia/Shanghai \
    LANG=en_US.UTF-8 \
    LC_ALL=en_US.UTF-8 \
    OPENCV_VERSION=4.7.0 \
    DEBIAN_FRONTEND=noninteractive

RUN DEBIAN_FRONTEND=noninteractive apt-get update && apt-get install -y --no-install-recommends \
    build-essential patchelf tmux net-tools htop nano iputils-ping \
    autoconf automake libatlas-base-dev libgoogle-glog-dev libbz2-dev libc-ares2 \
    libleveldb-dev liblmdb-dev libprotobuf-dev libsnappy-dev libtool nasm protobuf-compiler pkg-config unzip sox \
    libsndfile1 libpng-dev libhdf5-dev gfortran rapidjson-dev ninja-build libedit-dev rsync && \
    rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y locales tzdata && \
    locale-gen "$LANG" && update-locale LANG="$LANG" LC_ALL="$LC_ALL" && \
    ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

# Optional build-time package mirror; keep the base pip configuration by default.
ARG PIP_INDEX_URL

FROM base as sglang

WORKDIR /sgl-workspace/sglang

RUN pip install nvidia-cudnn-cu12==9.20.0.48

FROM base as train

ARG PREBUILD_CACHE_TAR_URL
COPY docker/scripts/export_train_wheels.py /opt/relax/export_train_wheels.py

# Save the inference fork before either training installation writes flash_mla.
RUN --mount=type=bind,source=docker/scripts/preserve_sgl_flash_mla.py,target=/tmp/preserve_sgl_flash_mla.py \
    python /tmp/preserve_sgl_flash_mla.py

# Build for the base Torch ABI without relying on a guessed GitHub wheel URL.
RUN if [ -n "${PREBUILD_CACHE_TAR_URL}" ]; then \
        mkdir -p /tmp/train-wheels && \
        curl --fail --location --retry 3 "${PREBUILD_CACHE_TAR_URL}" -o /tmp/train-wheels.tar && \
        tar -xf /tmp/train-wheels.tar -C /tmp/train-wheels && \
        python /opt/relax/export_train_wheels.py check /tmp/train-wheels && \
        MODELOPT_VERSION=$(python -c 'import json; print(json.load(open("/tmp/train-wheels/manifest.json"))["packages"]["nvidia-modelopt"])') && \
        pip install --no-cache-dir --force-reinstall --no-deps /tmp/train-wheels/*.whl && \
        pip install --no-cache-dir /tmp/train-wheels/*.whl \
            "nvidia-modelopt[torch]==${MODELOPT_VERSION}" "flash-linear-attention==0.4.2" "tilelang==0.1.12" \
            "numpy<2" "scipy<1.18" "ml-dtypes<0.6" nvidia-cudnn-cu12==9.20.0.48 && \
        rm -rf /tmp/train-wheels /tmp/train-wheels.tar; \
    else \
        FLASH_ATTENTION_FORCE_BUILD=TRUE MAX_JOBS=64 pip -v install flash-attn==2.7.4.post1 --no-build-isolation --no-cache-dir && \
    pip install --no-cache-dir flash-linear-attention==0.4.2 && \
    pip install --no-cache-dir tilelang -f https://tile-ai.github.io/whl/nightly/cu128/; \
    fi

# DeepSeek-V4 DSA deps, both listed under mcore's `no_pypi_wheels` so built from pinned source:
#   - fast-hadamard-transform: required by the Lightning Indexer (dsa.rotate_activation asserts on it)
#   - FlashMLA: fused DSA sparse attention; without it the CSA backward is quadratic in seq len
#     (mcore only allows the fusion on SM90 when dsa_indexer_loss_coeff == 0)
ARG FLASH_MLA_COMMIT=b7643bd54521f563b839b98289b5cd048c062ba2
RUN if [ -z "${PREBUILD_CACHE_TAR_URL}" ]; then \
        MAX_JOBS=64 pip install --no-cache-dir --no-build-isolation --no-deps \
        git+https://github.com/Dao-AILab/fast-hadamard-transform.git@f134af63deb2df17e1171a9ec1ea4a7d8604d5ca && \
    git clone --recurse-submodules https://github.com/deepseek-ai/FlashMLA.git /opt/FlashMLA && \
    cd /opt/FlashMLA && git checkout ${FLASH_MLA_COMMIT} && \
    git submodule update --init --recursive && \
    MAX_JOBS=64 pip install --no-cache-dir --no-build-isolation --no-deps . && \
    cd / && python -c "import flash_mla; assert hasattr(flash_mla, 'flash_mla_sparse_fwd'), \
        'flash_mla built but flash_mla_sparse_fwd missing'" && \
    rm -rf /opt/FlashMLA; \
    fi

# FA3 (Hopper flash-attention), built from source. This commit's _flash_attn_forward carries
# window_size_left/right to match TE 2.14.1 (docs/draft/sglang-0.5.12-upgrade-plan.md §8.4).
# The `cp` exposes flash_attn_3.flash_attn_interface, which is what TE imports. BUT this commit's
# setup.py (py_modules=["flash_attn_interface"]) ALSO installs a *top-level* flash_attn_interface.py
# (into the egg root). That top-level module and the copied flash_attn_3/flash_attn_interface.py
# both register the torch custom op flash_attn_3::_flash_attn_forward; a second import in the same
# process _destroy()s the Library TE bound to, so a later dispatch reads an empty schema
# (use-after-free) and every actor forward crashes with `schema_.has_value() INTERNAL ASSERT
# FAILED` (§8.5). Strip the stray top-level module (site-packages root + egg root). Keep
# flash_attn_config.py: flash_attn_3/flash_attn_interface.py does `from flash_attn_config import
# CONFIG` at forward time, so deleting it would break the forward with ModuleNotFoundError.
RUN if [ -z "${PREBUILD_CACHE_TAR_URL}" ]; then \
        MAX_JOBS=64 \
    cd /opt && git clone https://github.com/Dao-AILab/flash-attention.git && \
    cd flash-attention/ && \
    git checkout 0f82fead0b2d59f6390c62a1d74e927159bc5a7b && \
    git submodule update --init && \
    cd hopper/ && \
    MAX_JOBS=96 python setup.py install && \
    export python_path=`python -c "import site; print(site.getsitepackages()[0])"` && \
    mkdir -p $python_path/flash_attn_3 && \
    cp flash_attn_interface.py $python_path/flash_attn_3/flash_attn_interface.py && \
    find $python_path -maxdepth 1 -name flash_attn_interface.py -delete && \
    find $python_path -maxdepth 2 -path '*.egg/flash_attn_interface.py' -delete && \
    cd / && python -c "import importlib.util as u; assert u.find_spec('flash_attn_interface') is None, 'stray top-level flash_attn_interface still importable'; import flash_attn_config" && \
    rm -rf /opt/flash-attention/; \
    fi

RUN if [ -z "${PREBUILD_CACHE_TAR_URL}" ]; then \
        NVTE_PYTORCH_FORCE_BUILD=TRUE pip -v install --no-cache-dir --no-build-isolation "transformer_engine[pytorch]==2.14.1" && \
    TMS_CUDA_MAJOR=$(python -c 'import torch; print(torch.version.cuda.split(".")[0])') pip install git+https://github.com/redai-studio/torch_memory_saver.git@8bc7755860036dc37a9f9b10b9240dae3e7b453b --no-cache-dir --force-reinstall && \
    pip install "nvidia-modelopt[torch]>=0.37.0" --no-build-isolation --no-cache-dir && \
    pip install "numpy<2" "scipy<1.18" "ml-dtypes<0.6" nvidia-cudnn-cu12==9.20.0.48 --no-cache-dir && \
    NVCC_APPEND_FLAGS="--threads 32" \
    pip -v install --disable-pip-version-check --no-cache-dir \
    --no-build-isolation \
    --config-settings "--build-option=--cpp_ext --cuda_ext --parallel 8" \
    git+https://github.com/NVIDIA/apex.git@10417aceddd7d5d05d7cbf7b0fc2daad1105f8b4; \
    fi

WORKDIR /root

# Build the INT4 fake-quant CUDA extension required by INT4 QAT rollout weight sync.
COPY relax/backends/megatron/kernels/int4_qat /tmp/int4_qat
RUN if [ -z "${PREBUILD_CACHE_TAR_URL}" ]; then \
        cd /tmp/int4_qat && \
    pip install . --no-build-isolation --no-cache-dir && \
    rm -rf /tmp/int4_qat; \
    else rm -rf /tmp/int4_qat; fi

# Keep the training data stack compatible with NumPy 1.26.
COPY docker/scripts/repair_te_wheel_metadata.py \
    docker/patch/transformer_engine/2.14.1-cu12-wheel-tag.patch /opt/relax/
RUN pip install --no-cache-dir --no-deps pandas==3.0.6 pyarrow==24.0.0 && \
    python /opt/relax/repair_te_wheel_metadata.py /opt/relax/2.14.1-cu12-wheel-tag.patch && \
    pip check && python -c "import pandas, pyarrow, datasets"

ARG TRAIN_IMAGE=train
# Build the CUDA 12 HybridEP wheel against the same Torch ABI as the final image.
FROM ${TRAIN_IMAGE} as hybridep_builder
COPY docker/patch/deepep/eb9cee7-hybridep-namespace.patch /tmp/hybridep-namespace.patch
ARG HYBRID_EP_COMMIT
ARG HYBRID_EP_CUDA_ARCH_LIST=9.0
RUN pip install --no-deps "nvidia-nvshmem-cu12==3.4.5" "pynvml==13.0.1" && \
    git clone --no-checkout https://github.com/deepseek-ai/DeepEP.git /tmp/HybridEP && \
    cd /tmp/HybridEP && git checkout --detach "$HYBRID_EP_COMMIT" && \
    test "$(git rev-parse HEAD)" = "$HYBRID_EP_COMMIT" && \
    patch --batch --forward --fuzz=0 -p1 < /tmp/hybridep-namespace.patch && \
    CUDA_VISIBLE_DEVICES="" TORCH_CUDA_ARCH_LIST="$HYBRID_EP_CUDA_ARCH_LIST" HYBRID_EP_MULTINODE=0 \
        CPATH="/usr/local/cuda/include/cccl${CPATH:+:$CPATH}" \
        LIBRARY_PATH="/usr/local/cuda/lib64/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}" \
        MAX_JOBS=16 pip wheel --no-build-isolation --no-deps --wheel-dir /opt/ep-wheels .

# Build the patched router against the same Python/libc as the final image.
FROM ${TRAIN_IMAGE} as router_builder

ARG ROUTER_RUST_VERSION=1.97.1
# Override these build args when CI requires an approved Rust mirror.
ARG RUSTUP_DIST_SERVER=https://static.rust-lang.org
ARG RUSTUP_UPDATE_ROOT=https://static.rust-lang.org/rustup
ARG ROUTER_RUSTUP_INIT_URL=https://sh.rustup.rs
ARG ROUTER_BUILD_JOBS=16
ENV PATH=/root/.cargo/bin:${PATH} \
    CARGO_BUILD_JOBS=${ROUTER_BUILD_JOBS} \
    CARGO_PROFILE_RELEASE_LTO=false \
    CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl git libssl-dev pkg-config protobuf-compiler && \
    rm -rf /var/lib/apt/lists/* && \
    curl --proto '=https' --tlsv1.2 --fail --location --retry 3 --retry-all-errors \
        --connect-timeout 30 --max-time 300 "$ROUTER_RUSTUP_INIT_URL" -o /tmp/rustup-init.sh && \
    (for attempt in 1 2 3; do \
        if sh /tmp/rustup-init.sh -y --profile minimal --default-toolchain "${ROUTER_RUST_VERSION}"; then \
            exit 0; \
        fi; \
        if [ "$attempt" -eq 3 ]; then exit 1; fi; \
        sleep 5; \
    done) && \
    python -m pip install --no-cache-dir "maturin==1.9.6"
COPY docker/patch/sglang-router /tmp/router-patch
COPY docker/scripts/build_sglang_router.sh /tmp/build_sglang_router.sh
RUN bash /tmp/build_sglang_router.sh /tmp/router-patch /opt/router-wheels

# Build top-level Mooncake-TENT (USE_TENT=ON) from pinned community source.
FROM ${TRAIN_IMAGE} as mooncake_tent_builder
ARG MOONCAKE_COMMIT
RUN DEBIAN_FRONTEND=noninteractive apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake curl git patchelf pkg-config \
        libasio-dev libcli11-dev libcurl4-openssl-dev libgflags-dev \
        libgoogle-glog-dev libhiredis-dev libibverbs-dev libjsoncpp-dev \
        libnuma-dev liburing-dev libxxhash-dev libyaml-cpp-dev libzstd-dev && \
    rm -rf /var/lib/apt/lists/*
RUN --mount=type=bind,source=docker/scripts/build_mooncake_tent.py,target=/tmp/build_mooncake_tent.py \
    git clone https://github.com/kvcache-ai/Mooncake.git /tmp/Mooncake && \
    cd /tmp/Mooncake && git checkout --detach "$MOONCAKE_COMMIT" && \
    test "$(git rev-parse HEAD)" = "$MOONCAKE_COMMIT" && \
    git submodule update --init --recursive && \
    env -u LD_PRELOAD CUDA_VISIBLE_DEVICES="" python /tmp/build_mooncake_tent.py /opt/tent-wheels --source-dir /tmp/Mooncake && \
    cd / && rm -rf /tmp/Mooncake

FROM ${TRAIN_IMAGE} as relax

WORKDIR /root

ARG PATCH_VERSION=latest
ARG ENABLE_SGLANG_PATCH=1
ARG HYBRID_EP_COMMIT
ENV RELAX_HYBRID_EP_COMMIT=${HYBRID_EP_COMMIT}

ARG MEGATRON_BRIDGE_COMMIT=137121984ab50b00c7ee5ba38af9086b0ed2faab
ENV MEGATRON_BRIDGE_COMMIT=${MEGATRON_BRIDGE_COMMIT} \
    PYTHONPATH=/root/Megatron-LM/

RUN rm -rf /root/Megatron-LM && git clone https://github.com/NVIDIA-NeMo/Megatron-Bridge.git && \
    cd /root/Megatron-Bridge/ && git checkout ${MEGATRON_BRIDGE_COMMIT} && \
    git submodule update --init --recursive && ./scripts/switch_mcore.sh dev && \
    mkdir /root/Megatron-LM &&\
    cp -r /root/Megatron-Bridge/src/megatron /root/Megatron-LM/ && \
    rsync -avP /root/Megatron-Bridge/3rdparty/Megatron-LM/megatron/ /root/Megatron-LM/megatron/ && \
    rm -rf /root/Megatron-Bridge

# Use HTTPS for the stock Ubuntu archives behind build proxies.
RUN for sources in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do \
        [ -f "$sources" ] || continue; \
        sed -i 's#http://\(archive\|security\)\.ubuntu\.com/#https://\1.ubuntu.com/#g' "$sources" || exit 1; \
    done \
    && wget -q https://github.com/apptainer/apptainer/releases/download/v1.4.1/apptainer_1.4.1_amd64.deb \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        libcurl4t64 libgflags2.2 libgoogle-glog0v6t64 libhiredis1.1.0 \
        libibverbs1 libjsoncpp25 libnuma1 liburing2 libyaml-cpp0.8 \
        ./apptainer_1.4.1_amd64.deb \
    && rm apptainer_1.4.1_amd64.deb \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt

RUN --mount=type=bind,from=mooncake_tent_builder,source=/opt/tent-wheels,target=/tmp/tent-wheels \
    pip install --no-cache-dir "ray[default,serve]==2.56.1" && \
    pip install --ignore-installed PyJWT && \
    sed -i 's/^huggingface_hub==1\.7\.2$/huggingface_hub==1.33.0/' /tmp/requirements.txt && \
    pip install -r /tmp/requirements.txt --no-cache-dir && \
    pip install --no-cache-dir "compressed_tensors>=0.13.0" tensordict==0.10.0 pyvers==0.1.0 'nvidia-modelopt[hf]==0.44.0' --no-deps && \
    python -m pip install --no-cache-dir --no-deps --force-reinstall \
        "transferqueue @ git+https://github.com/redai-studio/TransferQueue.git@806f2167578cc4572df631bcc77a1c3b50bfc9d9" && \
    python -m pip install --no-index --no-deps --force-reinstall \
        /tmp/tent-wheels/mooncake_tent-0.3.12.post1+df4fa101-*.whl && \
    python -c "import importlib.metadata as m, importlib.util as u, pathlib; assert m.version('mooncake-tent') == '0.3.12.post1+df4fa101'; spec = u.find_spec('tent'); assert spec and spec.origin and pathlib.Path(spec.origin).is_file()"

# MCore's pinned revision requires the NVRx 0.6 async checkpoint API.
# Build the fixed v0.6.0 source for bases older than the wheel's glibc 2.39.
# The final stage also covers externally supplied TRAIN_IMAGE builds.
RUN pip install --no-cache-dir \
    "nvidia-resiliency-ext @ git+https://github.com/NVIDIA/nvidia-resiliency-ext.git@6c5f2a13c7688d92a7ac7ee6e464721eb8b7345d"

# Pin both FLA distributions in the final stage, including external TRAIN_IMAGE builds.
RUN pip install --no-cache-dir --force-reinstall --no-deps \
    "fla-core==0.5.2" "flash-linear-attention==0.5.2"

# Keep KDA precision, Qwen output configuration and all convolution entries together.
ENV RELAX_FLA_CONV_NB_MODE=auto
COPY docker/patch/fla/0.5.2.patch /tmp/fla.patch
RUN cd "$(python -c 'import importlib.util; from pathlib import Path; print(Path(importlib.util.find_spec("fla").origin).parent.parent)')" && \
    patch --batch --forward --fuzz=0 -p1 < /tmp/fla.patch && \
    python -m compileall -q fla/modules/conv/triton && rm /tmp/fla.patch

# Install the R3 + PD DP-aware router after requirements, including external TRAIN_IMAGE builds.
COPY --from=router_builder /opt/router-wheels /tmp/router-wheels
RUN python -m pip install --no-cache-dir --force-reinstall --no-deps /tmp/router-wheels/*.whl && \
    python -c "import json, importlib.resources as r, sglang_router; from sglang_router import sglang_router_rs; \
        b = json.loads(r.files('sglang_router').joinpath('_relax_build.json').read_text()); \
        assert sglang_router.__version__ == b['version'] == '0.3.2+slime.dpaware'; \
        assert b['source_commit'] == '9daabcd801c861088d93b8ce8a2a831490ce4bee'; print(b)" && \
    rm -rf /tmp/router-wheels


# The complete CUDA patch retains its provenance in the final image.
COPY docker/patch/${PATCH_VERSION}/megatron.patch /root/Megatron-LM/megatron.patch
RUN cd /root/Megatron-LM && \
    for profile in common cu13; do \
        sed -n "/^# BEGIN $profile\$/,/^# END $profile\$/p" megatron.patch | git apply --check - && \
        sed -n "/^# BEGIN $profile\$/,/^# END $profile\$/p" megatron.patch | git apply - || exit 1; \
    done && \
    sha256sum megatron.patch > /etc/relax-megatron-patch.sha256 && \
    python -m compileall -q megatron && \
    apt update && apt install -y jq

# The base recipe builds the v1 Rust extension with Torch 2.13+cu129.
ENV RELAX_SGLANG_VERSION=1.0.0 SGLANG_RUST_BUILD_MODE=never
COPY docker/patch/sglang/v1.0.0.patch /sgl-workspace/sglang/sglang.patch
# Older TRAIN_IMAGE builds already patched this interface. Start from the pinned source.
RUN cd /sgl-workspace/sglang && \
    test "$(git rev-parse HEAD)" = "168f85b3a1d85935da845cef2dd7fdd777329db1" && \
    python -c 'import torch; assert torch.version.cuda == "12.9" and torch.__version__ == "2.13.0+cu129"' && \
    git restore --source=HEAD -- python/sglang/kernels/ops/attention/flash_mla_interface.py && \
    if [ "$ENABLE_SGLANG_PATCH" = "1" ]; then \
        git apply sglang.patch; \
    else \
        git apply --include=python/pyproject.toml \
            --include=python/sglang/kernels/ops/attention/flash_mla_interface.py sglang.patch; \
    fi && \
    sha256sum sglang.patch > /etc/relax-sglang-patch.sha256

# Shared experiment fixes belong in the default CUDA 12 build as well. Keep its
# NumPy<2, TE 2.14 and CUDA 12 libraries; do not install the 280G Blackwell cu13/v2 stack.
COPY docker/scripts/install_legacy_fla.py \
    docker/scripts/validate_hybridep_install.py \
    docker/scripts/record_qwen35_runtime.py \
    docker/scripts/validate_final_runtime.py \
    docker/scripts/check_gpu_imports.py \
    docker/scripts/repair_te_wheel_metadata.py /opt/relax/
COPY docker/patch/fla/0.4.2-legacy-runtime.patch /tmp/fla042.patch
RUN python /opt/relax/install_legacy_fla.py --target /opt/relax/compat/fla-0.4.2 \
        --patch /tmp/fla042.patch --manifest /etc/relax-fla042-runtime.json && \
    rm /tmp/fla042.patch
COPY --from=hybridep_builder /opt/ep-wheels /tmp/ep-wheels
COPY docker/cu12-runtime-requirements.txt /opt/relax/cu12-runtime-requirements.txt
COPY docker/patch/transformer_engine/2.14.1-cu12-wheel-tag.patch /opt/relax/te-wheel-tag.patch
# The CU129 frontend wheel retains the upstream 1.32.0 Python sources.
COPY docker/patch/cudnn/1.32.0-dsa-sm90-signature-cache.patch /tmp/cudnn-dsa-sm90-signature-cache.patch
# Resolve late so existing compiled layers remain cached. NIXL packages both
# backends, but dispatches to cu12 based on Torch; this does not change CUDA.
# Pin Qwen3.8 HF support without replacing the CUDA/Torch/TE/DeepEP stack.
RUN python -c 'import importlib.metadata as m; print("\n".join("{}=={}".format(d.metadata["Name"], d.version) for d in m.distributions() if d.metadata["Name"].lower().replace("_", "-") in ("torch", "torchvision", "torchaudio", "triton", "transformer-engine", "transformer-engine-cu12", "transformer-engine-torch") or d.metadata["Name"].lower().startswith("nvidia-")))' > /tmp/cu12-abi-constraints.txt && \
    pip install --no-cache-dir -c /tmp/cu12-abi-constraints.txt -r /opt/relax/cu12-runtime-requirements.txt && \
    python /opt/relax/repair_te_wheel_metadata.py /opt/relax/te-wheel-tag.patch && \
    pip install --no-deps "nvidia-nvshmem-cu12==3.4.5" "pynvml==13.0.1" && \
    pip install --force-reinstall --no-deps /tmp/ep-wheels/*.whl && \
    rm -r /tmp/ep-wheels && \
    pip install --no-cache-dir setuptools-scm==9.2.2 && \
    SGLANG_BUILD_RUST_EXTS=none SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG="$RELAX_SGLANG_VERSION" \
        pip install --no-cache-dir --no-deps --no-build-isolation -e /sgl-workspace/sglang/python && \
    pip install --no-cache-dir -c /tmp/cu12-abi-constraints.txt transformers==5.23.0 tokenizers==0.23.2 && \
    pip uninstall -y nvidia-cuda-nvcc && \
    python -c 'from importlib.metadata import version; \
        assert version("transformers") == "5.23.0"; assert version("tokenizers") == "0.23.2"; \
        assert version("sglang") == "1.0.0"; \
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING; \
        assert CONFIG_MAPPING["qwen4_exp"].model_type == "qwen4_exp"; \
        import sglang.srt.configs.qwen3_asr' && \
    python /opt/relax/validate_hybridep_install.py && \
    CUDNN_SITE="$(python -c 'import importlib.metadata as m; \
        assert m.version("nvidia-cudnn-frontend") == "1.32.0+cu12", "DSA SM90 patch requires cuDNN Frontend 1.32.0+cu12"; \
        assert m.version("nvidia-cutlass-dsl") == "4.8.0", "DSA SM90 patch requires CuTe DSL 4.8.0"; \
        print(m.distribution("nvidia-cudnn-frontend").locate_file(""))')" && \
    patch --batch --forward --fuzz=0 -d "$CUDNN_SITE" -p1 < /tmp/cudnn-dsa-sm90-signature-cache.patch && \
    python -m py_compile "$CUDNN_SITE/cudnn/deepseek_sparse_attention/sparse_attention_backward/_interface_sm90.py" \
        "$CUDNN_SITE/cudnn/deepseek_sparse_attention/sparse_attention_backward/dsa_bwd_sm90.py" && \
    rm /tmp/cudnn-dsa-sm90-signature-cache.patch

# Match the Blackwell Muon wheel while keeping the CUDA 12 runtime stack pinned.
RUN printf '%s\n' 'emerging-optimizers==0.3.0 --hash=sha256:e993682a8b93b6953b3056b0d4e2714e3a3182b0c85f456bcc78d76cd7b47429' | \
        python -m pip install --no-cache-dir --only-binary=:all: --no-deps --require-hashes -r /dev/stdin && \
    python -c "from megatron.core import optimizer; assert optimizer.HAVE_EMERGING_OPTIMIZERS and 'muon' in optimizer._EMERGING_OPTIMIZERS" && \
    python /opt/relax/validate_final_runtime.py --profile cu12

RUN TMS_LIB_DIR="$(python -c 'from pathlib import Path; import torch_memory_saver; print(Path(torch_memory_saver.__file__).parent.parent)')" && \
    test -f "${TMS_LIB_DIR}/torch_memory_saver_hook_mode_preload_cu12.abi3.so" && \
    ln -sf torch_memory_saver_hook_mode_preload_cu12.abi3.so \
        "${TMS_LIB_DIR}/torch_memory_saver_hook_mode_preload.abi3.so"

RUN python -c 'from sglang.srt.mem_cache.rust_tree_core.extension import bindings; \
    assert all(hasattr(cls, method) for cls in (bindings.RustUnifiedTreeCoreBinding, bindings.RustBigramUnifiedTreeCoreBinding) \
    for method in ("begin_insert", "resume_insert", "end_insert", "has_ongoing_insert"))'
