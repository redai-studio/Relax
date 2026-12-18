// Copyright (c) 2026 Relax Authors. All Rights Reserved.
// Restrict direct row and column destinations to one TE grouped cast on this
// thread.
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <stdexcept>
#include <transformer_engine/hadamard_transform.h>

extern "C" void q38_direct_native(const NVTEGroupedTensor, NVTEGroupedTensor,
                                  const NVTETensor,
                                  const NVTEQuantizationConfig, NVTETensor,
                                  cudaStream_t, const int32_t *, int64_t);

namespace {
struct Request {
  void *data = nullptr;
  void *scale = nullptr;
  const void *input = nullptr;
  size_t data_bytes = 0;
  size_t scale_bytes = 0;
  size_t rows = 0;
  size_t columns = 0;
  uint64_t calls = 0;
};
struct ColumnRequest {
  void *data = nullptr;
  void *scale = nullptr;
  const void *input = nullptr;
  const int32_t *ends = nullptr;
  size_t experts = 0;
  size_t final_rows = 0;
  size_t rows = 0;
  size_t columns = 0;
  int64_t start = 0;
  uint64_t calls = 0;
};
thread_local Request request;
thread_local ColumnRequest column_request;

template <typename Function> Function next_symbol(const char *name) {
  void *address = dlsym(RTLD_NEXT, name);
  if (address == nullptr) {
    std::fprintf(stderr, "NVFP4 output adapter cannot resolve %s: %s\n", name,
                 dlerror());
    std::abort();
  }
  return reinterpret_cast<Function>(address);
}

size_t stored_elements(const NVTEBasicTensor &tensor) {
  if (tensor.shape.ndim != 1)
    throw std::runtime_error("Expected flat NVFP4 byte storage");
  return tensor.shape.data[0];
}

class OutputScope {
public:
  OutputScope(NVTEGroupedTensor tensor, bool column)
      : tensor_(tensor), column_(column) {
    static auto get = next_symbol<decltype(&nvte_get_grouped_tensor_param)>(
        "nvte_get_grouped_tensor_param");
    data_field_ = column ? kNVTEGroupedColumnwiseData : kNVTEGroupedRowwiseData;
    scale_field_ =
        column ? kNVTEGroupedColumnwiseScaleInv : kNVTEGroupedRowwiseScaleInv;
    get(tensor_, data_field_, &data_, sizeof(data_), nullptr);
    get(tensor_, scale_field_, &scale_, sizeof(scale_), nullptr);
    size_t data_bytes = column
                            ? column_request.rows * column_request.columns / 2
                            : request.data_bytes;
    size_t scale_bytes = column
                             ? column_request.rows * column_request.columns / 16
                             : request.scale_bytes;
    if (!data_.data_ptr || !scale_.data_ptr || data_.dtype != kNVTEFloat4E2M1 ||
        scale_.dtype != kNVTEFloat8E4M3 ||
        stored_elements(data_) != data_bytes ||
        stored_elements(scale_) != scale_bytes) {
      throw std::runtime_error(
          "Native NVFP4 allocation differs from exact scoped local chunk");
    }
  }
  ~OutputScope() noexcept {
    try {
      set(scale_field_, scale_);
      set(data_field_, data_);
    } catch (...) {
      std::terminate();
    }
  }
  OutputScope(const OutputScope &) = delete;
  OutputScope &operator=(const OutputScope &) = delete;
  void apply() {
    auto data = data_, scale = scale_;
    data.data_ptr = column_ ? column_request.data : request.data;
    scale.data_ptr = column_ ? column_request.scale : request.scale;
    // Retain TE's local allocation metadata; only the specialized device writer
    // sees the full-expert Ends and global destination stride.
    set(data_field_, data);
    set(scale_field_, scale);
  }

private:
  void set(NVTEGroupedTensorParam field, const NVTEBasicTensor &value) {
    static auto native_set =
        next_symbol<decltype(&nvte_set_grouped_tensor_param)>(
            "nvte_set_grouped_tensor_param");
    native_set(tensor_, field, &value, sizeof(value));
  }
  NVTEGroupedTensor tensor_;
  bool column_;
  NVTEGroupedTensorParam data_field_, scale_field_;
  NVTEBasicTensor data_{}, scale_{};
};
} // namespace

extern "C" int q38_nvfp4_begin_row_output(void *data, size_t data_bytes,
                                          void *scale, size_t scale_bytes,
                                          const void *input, size_t rows,
                                          size_t columns) {
  if (request.data != nullptr)
    return 1;
  if (!data || !scale || !input || !data_bytes || !scale_bytes || !rows ||
      !columns || reinterpret_cast<uintptr_t>(data) % 16 ||
      reinterpret_cast<uintptr_t>(scale) % 16)
    return 2;
  request = {data, scale, input, data_bytes, scale_bytes, rows, columns, 0};
  return 0;
}

extern "C" uint64_t q38_nvfp4_end_row_output() {
  uint64_t calls = request.calls;
  request = {};
  return calls;
}

extern "C" int q38_nvfp4_begin_column_output(void *data, void *scale,
                                             const void *input,
                                             const int32_t *ends,
                                             size_t experts, size_t final_rows,
                                             size_t rows, size_t columns,
                                             int64_t start) {
  if (column_request.data != nullptr)
    return 1;
  if (!request.data || !data || !scale || !input || !ends || experts == 0 ||
      experts > 64 || final_rows == 0 || final_rows % 256 || rows < 256 ||
      rows % 256 || columns == 0 || columns % 128 || start < 0 || start % 256 ||
      static_cast<uint64_t>(start) + rows > final_rows ||
      request.input != input || request.rows != rows ||
      request.columns != columns || reinterpret_cast<uintptr_t>(data) % 16 ||
      reinterpret_cast<uintptr_t>(scale) % 16 ||
      reinterpret_cast<uintptr_t>(ends) % alignof(int32_t))
    return 2;
  column_request = {data,       scale, input,   ends,  experts,
                    final_rows, rows,  columns, start, 0};
  return 0;
}

extern "C" uint64_t q38_nvfp4_end_column_output() {
  uint64_t calls = column_request.calls;
  column_request = {};
  return calls;
}

extern "C" void nvte_group_hadamard_transform_cast_fusion_graph_safe(
    const NVTEGroupedTensor input, NVTEGroupedTensor output,
    const NVTETensor hadamard_matrix, const NVTEQuantizationConfig quant_config,
    NVTETensor quant_workspace, cudaStream_t stream) {
  static auto native = next_symbol<
      decltype(&nvte_group_hadamard_transform_cast_fusion_graph_safe)>(
      "nvte_group_hadamard_transform_cast_fusion_graph_safe");
  if (request.data == nullptr) {
    if (column_request.data != nullptr)
      throw std::runtime_error("Column scope requires row scope");
    native(input, output, hadamard_matrix, quant_config, quant_workspace,
           stream);
    return;
  }
  if (request.calls != 0)
    throw std::runtime_error("More than one native cast in row scope");
  static auto get = next_symbol<decltype(&nvte_get_grouped_tensor_param)>(
      "nvte_get_grouped_tensor_param");
  NVTEBasicTensor source{};
  get(input, kNVTEGroupedRowwiseData, &source, sizeof(source), nullptr);
  if (source.data_ptr != request.input || source.dtype != kNVTEBFloat16 ||
      source.shape.ndim != 2 || source.shape.data[0] != request.rows ||
      source.shape.data[1] != request.columns) {
    throw std::runtime_error("Unexpected native input inside output scope");
  }
  OutputScope row_guard(output, false);
  row_guard.apply();
  ++request.calls;
  if (column_request.data != nullptr) {
    if (column_request.calls != 0 || column_request.input != source.data_ptr ||
        nvte_grouped_tensor_num_tensors(input) != column_request.experts) {
      throw std::runtime_error(
          "Unexpected native grouped input inside column scope");
    }
    OutputScope column_guard(output, true);
    column_guard.apply();
    ++column_request.calls;
    q38_direct_native(input, output, hadamard_matrix, quant_config,
                      quant_workspace, stream, column_request.ends,
                      column_request.start);
  } else {
    native(input, output, hadamard_matrix, quant_config, quant_workspace,
           stream);
  }
}
