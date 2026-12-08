#!/usr/bin/env bash
set -eo pipefail
arch=$(uname -m)
root=/opt/fused-ops
materials=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

prepare_runtime() (
    set -euo pipefail
    local target=$1 package sha256 work runtime=libstdc++.so.6.0.32
    case "$arch" in
        x86_64)
            package=linux-64/libstdcxx-ng-13.2.0-hc0a3c3a_13.conda
            sha256=143171c6084e526122cc2976fbbfadf7b9f50e5d13036adf20feb7ed9d036dd2
            ;;
        aarch64)
            package=linux-aarch64/libstdcxx-ng-13.2.0-h3f4de04_13.conda
            sha256=6d5c5664b4611cc5f4cf6bbd1fba8bd0864602d30994e1f2cd52f5315903c963
            ;;
        *) printf 'Unsupported architecture: %s\n' "$arch" >&2; exit 1 ;;
    esac

    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    curl -fsSL --max-time 120 "https://conda.anaconda.org/conda-forge/$package" -o "$work/runtime.conda"
    printf '%s  %s\n' "$sha256" "$work/runtime.conda" | sha256sum -c -
    unzip -p "$work/runtime.conda" 'pkg-*.tar.zst' |
        tar --zstd -xOf - "lib/$runtime" > "$work/$runtime"
    install -D -m 0644 "$work/$runtime" "$target/$runtime"
    ln -sfn "$runtime" "$target/libstdc++.so.6"
)

mkdir -p "$root/runtime/lib" "$root/src" "$root/dist/qsa"
prepare_runtime "$root/runtime/lib"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH="$root/runtime/lib:${LD_LIBRARY_PATH:-}"
export MAX_JOBS=${MAX_JOBS:-8}
export GIT_CONFIG_COUNT=2 GIT_CONFIG_KEY_0=core.autocrlf GIT_CONFIG_VALUE_0=false
export GIT_CONFIG_KEY_1=url.https://gitcode.com/cann/cmake.git.insteadOf
export GIT_CONFIG_VALUE_1=https://atomgit.com/cann/cmake.git
cd "$root/src"
git clone https://gitcode.com/cann/ops-transformer.git qhc-official
cd qhc-official
git checkout --detach c7e1420dac3feae14772eb8cdf32e46d5c43a5d5
bash build.sh --pkg --soc=ascend910_93 --ops=text_gated_residual,text_gated_residual_grad --vendor_name=qhcofficial -j8
bash build.sh --torch_extension --ops=text_gated_residual,text_gated_residual_grad --vendor_name=qhcofficial
bash "build_out/cann-ops-transformer-qhcofficial_linux-${arch}.run" --quiet --install-path="$root/qhc"
python3 -m pip install --no-index --no-deps build_out/cann_ops_transformer_qhcofficial-1.0.0-py3-none-any.whl
cd "$root/src"
git clone https://gitcode.com/cann/ops-transformer.git qsa-patched
cd qsa-patched
git checkout --detach bbcdd0b99dfc822112363fa1058f4641f3c717e5
patch="$materials/QSA.patch"
echo "824f772fe16c470d0d8b0282bacb236fc4fb335f59de2a8388c4ce385873d7d1  $patch" | sha256sum -c -
git apply --check "$patch"
git apply --index "$patch"
test "$(git write-tree)" = a52f5b483db11c2e55019b345dbb192306bb14e2
bash torch_extension/qwen38_fused_train_ops/build.sh "$root/dist/qsa"
python3 -m pip install --no-index --no-deps "$root"/dist/qsa/qwen38_fused_train_ops-*.whl
python3 -m qwen38_fused_train_ops.install --prefix "$root/qsa"
install -m 0644 "$materials/fused_ops_env.sh" "$root/env.sh"
