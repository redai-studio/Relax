# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Build and package top-level Mooncake-TENT (`tent`) from pinned community
source."""

import argparse
import base64
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from pathlib import Path


MOONCAKE_REPO_URL = "https://github.com/kvcache-ai/Mooncake.git"
MOONCAKE_COMMIT = "df4fa10146799029ee4bbc30a12eb7dac7e82afb"
PACKAGE_NAME = "mooncake_tent"
PACKAGE_VERSION = f"0.3.12.post1+{MOONCAKE_COMMIT[:8]}"


def _sha256_digest(data: bytes) -> tuple[str, str]:
    raw = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")
    return hashlib.sha256(data).hexdigest(), f"sha256={b64}"


def _wheel_tags() -> tuple[str, str, str]:
    py_ver = f"cp{sys.version_info.major}{sys.version_info.minor}"
    arch = platform.machine() or "x86_64"
    return py_ver, py_ver, f"linux_{arch}"


def _replace_exact_once(file_path: Path, old: str, new: str) -> None:
    content = file_path.read_text(encoding="utf-8")
    if new in content:
        return
    if content.count(old) != 1:
        raise RuntimeError(f"Expected exact single match while patching {file_path}")
    file_path.write_text(content.replace(old, new, 1), encoding="utf-8")


def _patch_mooncake_source(src: Path) -> None:
    """Apply RDMA MR deregistration error propagation and NVLink peer IPC
    handle cleanup patches to pinned Mooncake TENT source."""
    tent_root = src / "mooncake-transfer-engine/tent"

    _replace_exact_once(
        tent_root / "src/transport/rdma/context.cpp",
        """    void* region_addr = entry->addr;
    size_t region_length = entry->length;
    mr_set_mutex_.lock();
    mr_set_.erase(entry);
    const bool is_dmabuf = dmabuf_mr_set_.erase(entry) != 0;
    mr_set_mutex_.unlock();

    if (verbs_.ibv_dereg_mr(entry)) {
        const void* end = static_cast<const char*>(region_addr) + region_length;
        LOG(ERROR) << "Failed to unregister memory from " << region_addr
                   << " to " << end << " in RDMA device " << device_name_;
        return -1;
    }""",
        """    void* region_addr = entry->addr;
    size_t region_length = entry->length;
    if (verbs_.ibv_dereg_mr(entry)) {
        const void* end = static_cast<const char*>(region_addr) + region_length;
        LOG(ERROR) << "Failed to unregister memory from " << region_addr
                   << " to " << end << " in RDMA device " << device_name_;
        return -1;
    }
    mr_set_mutex_.lock();
    mr_set_.erase(entry);
    const bool is_dmabuf = dmabuf_mr_set_.erase(entry) != 0;
    mr_set_mutex_.unlock();""",
    )

    _replace_exact_once(
        tent_root / "src/transport/rdma/buffers.cpp",
        """Status LocalBufferManager::removeBuffer(BufferDesc& desc) {
    RWSpinlock::WriteGuard guard(lock_);
    AddressRange range((void*)desc.addr, desc.length);
    desc.lkey.clear();
    desc.rkey.clear();
    auto iter = buffer_list_.find(range);
    if (iter == buffer_list_.end()) return Status::OK();
    for (auto& elem : iter->second.mem_reg_map) {
        elem.first->unregisterMemReg(elem.second);
    }
    buffer_list_.erase(iter);
    return Status::OK();
}""",
        """Status LocalBufferManager::removeBuffer(BufferDesc& desc) {
    RWSpinlock::WriteGuard guard(lock_);
    AddressRange range((void*)desc.addr, desc.length);
    auto iter = buffer_list_.find(range);
    if (iter == buffer_list_.end()) {
        desc.lkey.clear();
        desc.rkey.clear();
        return Status::OK();
    }
    bool all_unregistered = true;
    for (auto reg_it = iter->second.mem_reg_map.begin();
         reg_it != iter->second.mem_reg_map.end();) {
        if (reg_it->first->unregisterMemReg(reg_it->second) == 0) {
            reg_it = iter->second.mem_reg_map.erase(reg_it);
        } else {
            all_unregistered = false;
            ++reg_it;
        }
    }
    if (!all_unregistered) {
        return Status::RdmaError(
            "Failed to deregister RDMA memory region; retaining MR tracking" LOC_MARK);
    }
    desc.lkey.clear();
    desc.rkey.clear();
    buffer_list_.erase(iter);
    return Status::OK();
}""",
    )

    _replace_exact_once(
        tent_root / "include/tent/transport/nvlink/nvlink_transport.h",
        """    Status mapRemoteMemory(SegmentID peer, void *address, size_t size) override;
    Status unmapRemoteMemory(SegmentID peer, void *address) override;""",
        """    Status mapRemoteMemory(SegmentID peer, void *address, size_t size) override;
    Status unmapRemoteMemory(SegmentID peer, void *address) override;
    void closeRemoteSegment(SegmentID target_id);""",
    )

    _replace_exact_once(
        tent_root / "src/transport/nvlink/nvlink_transport.cpp",
        """        installed_ = false;
    }
    return Status::OK();
}""",
        """        installed_ = false;
    }
    return Status::OK();
}

void NVLinkTransport::closeRemoteSegment(SegmentID target_id) {
    if (!installed_) return;
    RWSpinlock::WriteGuard guard(relocate_lock_);
    bool modified = false;
    auto vmm_it = vmm_mappings_.find(target_id);
    if (vmm_it != vmm_mappings_.end()) {
        for (auto& entry : vmm_it->second) {
            auto st = entry.second->release();
            if (!st.ok()) {
                LOG(WARNING) << "NVLink VMM release failed on closeRemoteSegment: "
                             << st.ToString();
            }
        }
        vmm_mappings_.erase(vmm_it);
        modified = true;
    }
    auto rel_it = relocate_map_.find(target_id);
    if (rel_it != relocate_map_.end()) {
        int saved_dev = -1;
        cudaGetDevice(&saved_dev);
        for (auto& by_addr : rel_it->second) {
            for (auto& by_dev : by_addr.second) {
                if (by_dev.second.cuda_id >= 0) {
                    cudaSetDevice(by_dev.second.cuda_id);
                }
                auto close_err = cudaIpcCloseMemHandle(by_dev.second.shm_addr);
                if (close_err != cudaSuccess) {
                    LOG(WARNING) << "cudaIpcCloseMemHandle failed on closeRemoteSegment: "
                                 << cudaGetErrorString(close_err);
                }
            }
        }
        if (saved_dev >= 0) {
            cudaSetDevice(saved_dev);
        }
        relocate_map_.erase(rel_it);
        modified = true;
    }
    if (modified) {
        relocate_generation_.fetch_add(1, std::memory_order_release);
    }
}""",
    )

    _replace_exact_once(
        tent_root / "src/runtime/transfer_engine_impl.cpp",
        """#ifdef USE_CUDA
#include "tent/platform/cuda.h"
#include "tent/platform/cuda_utils.h"
#endif""",
        """#ifdef USE_CUDA
#include "tent/platform/cuda.h"
#include "tent/platform/cuda_utils.h"
#include "tent/transport/nvlink/nvlink_transport.h"
#endif""",
    )

    _replace_exact_once(
        tent_root / "src/runtime/transfer_engine_impl.cpp",
        """Status TransferEngineImpl::closeSegment(SegmentID handle) {
    if (handle == LOCAL_SEGMENT_ID) return Status::OK();
#ifdef USE_XPU""",
        """Status TransferEngineImpl::closeSegment(SegmentID handle) {
    if (handle == LOCAL_SEGMENT_ID) return Status::OK();
#ifdef USE_CUDA
    if (auto* nvlink = dynamic_cast<NVLinkTransport*>(transport_list_[NVLINK].get()))
        nvlink->closeRemoteSegment(handle);
#endif
#ifdef USE_XPU""",
    )


def _prepare_source(source_dir: Path | None, work_dir: Path) -> Path:
    if source_dir is not None:
        src = source_dir.resolve()
    else:
        src = work_dir / "Mooncake"
        subprocess.run(["git", "clone", MOONCAKE_REPO_URL, str(src)], check=True)
        subprocess.run(["git", "-C", str(src), "checkout", "--detach", MOONCAKE_COMMIT], check=True)
        subprocess.run(
            ["git", "-C", str(src), "submodule", "update", "--init", "--recursive"],
            check=True,
        )
    head = subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
    if head != MOONCAKE_COMMIT:
        raise RuntimeError(f"Expected community Mooncake commit {MOONCAKE_COMMIT}, got {head}")
    _patch_mooncake_source(src)
    return src


def _collect_runtime_artifacts(build_dir: Path) -> list[tuple[str, Path]]:
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    tent_so = build_dir / "mooncake-transfer-engine/tent/src/python" / f"tent{ext_suffix}"
    if not tent_so.is_file():
        candidates = sorted((build_dir / "mooncake-transfer-engine/tent/src/python").glob("tent*.so"))
        if not candidates:
            raise FileNotFoundError(f"Missing built tent Python extension under {tent_so.parent}")
        tent_so = candidates[0]

    artifacts: dict[str, Path] = {tent_so.name: tent_so.resolve()}
    metrics_dir = build_dir / "mooncake-transfer-engine/tent/src/metrics"
    for so_file in sorted(metrics_dir.glob("libtent_metrics.so*")):
        if so_file.is_file() or so_file.is_symlink():
            artifacts[so_file.name] = so_file.resolve()

    common_dir = build_dir / "mooncake-common"
    if common_dir.is_dir():
        for pattern in (
            "libasio.so*",
            "libhiredis.so*",
            "liburing.so*",
            "libglog.so*",
            "libgflags.so*",
            "libunwind.so*",
        ):
            for so_file in sorted(common_dir.glob(pattern)):
                if so_file.is_file() or so_file.is_symlink():
                    artifacts[so_file.name] = so_file.resolve()

    bundled_prefixes = ("liburing.so", "libhiredis.so", "libyaml-cpp.so", "libjsoncpp.so")
    ldd_bin = shutil.which("ldd")
    if ldd_bin is not None:
        for so_path in list(artifacts.values()):
            proc = subprocess.run([ldd_bin, str(so_path)], capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                continue
            for line in proc.stdout.splitlines():
                parts = line.strip().split()
                if len(parts) >= 3 and parts[1] == "=>" and any(parts[0].startswith(p) for p in bundled_prefixes):
                    if (
                        parts[0] not in artifacts
                        and not parts[2].startswith(("not", "("))
                        and Path(parts[2]).is_file()
                    ):
                        artifacts[parts[0]] = Path(parts[2]).resolve()
    return sorted(artifacts.items())


def validate_wheel(wheel_path: Path) -> None:
    """Validate wheel archive structure and non-CUDA shared library linkages
    without accessing or dlopen-ing ``libcuda.so`` during image build."""
    with tempfile.TemporaryDirectory(prefix="relax-tent-verify-") as tmp:
        site_dir = Path(tmp) / "site"
        site_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(wheel_path, "r") as zf:
            zf.extractall(site_dir)
        ext_candidates = sorted(site_dir.glob("tent*.so"))
        if not ext_candidates:
            raise FileNotFoundError(f"Wheel {wheel_path} is missing top-level tent*.so")
        dist_info = site_dir / f"{PACKAGE_NAME}-{PACKAGE_VERSION}.dist-info"
        for meta_name in ("METADATA", "WHEEL", "RECORD", "_relax_build.json"):
            if not (dist_info / meta_name).is_file():
                raise FileNotFoundError(f"Wheel {wheel_path} is missing {dist_info.name}/{meta_name}")
        ldd_bin = shutil.which("ldd")
        if ldd_bin is not None:
            env = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}
            proc = subprocess.run(
                [ldd_bin, str(ext_candidates[0])],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            )
            for line in proc.stdout.splitlines():
                stripped = line.strip()
                if "not found" in stripped and not stripped.startswith("libcuda.so"):
                    raise RuntimeError(f"Unresolved non-driver shared library in {ext_candidates[0].name}: {stripped}")


def build(output_dir: Path, source_dir: Path | None = None, jobs: int | None = None) -> Path:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    build_jobs = str(jobs or min(os.cpu_count() or 8, 32))

    with tempfile.TemporaryDirectory(prefix="relax-mooncake-tent-") as tmp_root:
        work_dir = Path(tmp_root)
        src = _prepare_source(source_dir, work_dir)
        build_dir = src / "build" if source_dir is not None and (src / "build").is_dir() else (work_dir / "build")
        env = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}
        subprocess.run(
            [
                "cmake",
                "-S",
                str(src),
                "-B",
                str(build_dir),
                f"-DPython3_EXECUTABLE={sys.executable}",
                f"-DPYTHON_EXECUTABLE={sys.executable}",
                "-DCMAKE_INSTALL_RPATH=$ORIGIN",
                "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
                "-DUSE_TENT=ON",
                "-DUSE_CUDA=ON",
                "-DUSE_INTRA_NVLINK=ON",
                "-DUSE_IB=ON",
                "-DWITH_STORE=OFF",
                "-DWITH_STORE_RUST=OFF",
                "-DWITH_CONDUCTOR=OFF",
                "-DBUILD_UNIT_TESTS=OFF",
                "-DBUILD_EXAMPLES=OFF",
            ],
            env=env,
            check=True,
        )
        subprocess.run(
            ["cmake", "--build", str(build_dir), "--target", "tentpy", "-j", build_jobs],
            env=env,
            check=True,
        )

        stage_dir = work_dir / "stage"
        stage_dir.mkdir(parents=True, exist_ok=True)
        artifacts = _collect_runtime_artifacts(build_dir)
        patchelf = shutil.which("patchelf")
        staged_files: list[tuple[str, bytes]] = []
        artifact_hashes: dict[str, str] = {}
        for arc_name, real_path in artifacts:
            staged_path = stage_dir / arc_name
            shutil.copy2(real_path, staged_path)
            if patchelf is not None:
                subprocess.run([patchelf, "--set-rpath", "$ORIGIN", str(staged_path)], check=True)
            data = staged_path.read_bytes()
            hex_digest, _ = _sha256_digest(data)
            artifact_hashes[arc_name] = hex_digest
            staged_files.append((arc_name, data))

        py_tag, abi_tag, plat_tag = _wheel_tags()
        dist_info = f"{PACKAGE_NAME}-{PACKAGE_VERSION}.dist-info"
        metadata_bytes = (
            "Metadata-Version: 2.1\n"
            f"Name: {PACKAGE_NAME}\n"
            f"Version: {PACKAGE_VERSION}\n"
            "Summary: Mooncake TENT top-level Python extension built from pinned community source\n"
            f"Home-page: {MOONCAKE_REPO_URL}\n"
        ).encode("utf-8")
        wheel_bytes = (
            "Wheel-Version: 1.0\n"
            "Generator: relax-build-mooncake-tent\n"
            "Root-Is-Purelib: false\n"
            f"Tag: {py_tag}-{abi_tag}-{plat_tag}\n"
        ).encode("utf-8")
        build_meta_bytes = (
            json.dumps(
                {
                    "name": PACKAGE_NAME,
                    "version": PACKAGE_VERSION,
                    "source_repo": MOONCAKE_REPO_URL,
                    "source_commit": MOONCAKE_COMMIT,
                    "artifacts_sha256": artifact_hashes,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")

        staged_files.extend(
            [
                (f"{dist_info}/METADATA", metadata_bytes),
                (f"{dist_info}/WHEEL", wheel_bytes),
                (f"{dist_info}/_relax_build.json", build_meta_bytes),
            ]
        )

        record_lines: list[str] = []
        for arc_name, data in staged_files:
            _, rec_hash = _sha256_digest(data)
            record_lines.append(f"{arc_name},{rec_hash},{len(data)}")
        record_name = f"{dist_info}/RECORD"
        record_lines.append(f"{record_name},,")
        record_bytes = ("\n".join(record_lines) + "\n").encode("utf-8")

        wheel_name = f"{PACKAGE_NAME}-{PACKAGE_VERSION}-{py_tag}-{abi_tag}-{plat_tag}.whl"
        wheel_path = output_dir / wheel_name
        with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for arc_name, data in staged_files:
                info = zipfile.ZipInfo(arc_name)
                info.external_attr = 0o755 << 16 if arc_name.endswith(".so") or ".so." in arc_name else 0o644 << 16
                zf.writestr(info, data)
            zf.writestr(record_name, record_bytes)

        validate_wheel(wheel_path)
        return wheel_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Directory to write the built wheel")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Optional pre-cloned Mooncake source checkout pinned at MOONCAKE_COMMIT",
    )
    parser.add_argument("--jobs", type=int, default=None, help="Parallel build jobs")
    args = parser.parse_args()
    wheel = build(args.output_dir, source_dir=args.source_dir, jobs=args.jobs)
    print(f"Built and validated Mooncake-TENT wheel: {wheel}")


if __name__ == "__main__":
    main()
