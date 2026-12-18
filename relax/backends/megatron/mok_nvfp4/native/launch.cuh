// Copyright (c) 2026 Relax Authors. All Rights Reserved.
// Public-ABI bridge to TE v2.18 math with a global column destination.
// Opaque TE handles are never reinterpreted as private C++ structures.
#ifndef Q38_ENTRY
#define Q38_ENTRY q38_direct_native
#endif

namespace {
NVTEBasicTensor grouped_field(NVTEGroupedTensor tensor,
                              NVTEGroupedTensorParam field) {
  NVTEBasicTensor value{};
  nvte_get_grouped_tensor_param(tensor, field, &value, sizeof(value), nullptr);
  return value;
}
template <class T>
T quant_field(NVTEQuantizationConfig config,
              NVTEQuantizationConfigAttribute field) {
  T value{};
  nvte_get_quantization_config_attribute(config, field, &value, sizeof(value),
                                         nullptr);
  return value;
}
} // namespace

extern "C" void Q38_ENTRY(const NVTEGroupedTensor input,
                          NVTEGroupedTensor output,
                          const NVTETensor hadamard_matrix,
                          const NVTEQuantizationConfig quant_config,
                          NVTETensor quant_workspace, cudaStream_t stream,
                          const int32_t *column_ends,
                          int64_t column_chunk_start) {
  using namespace transformer_engine;
  const auto shape = nvte_get_grouped_tensor_logical_shape(input);
  const auto groups = nvte_grouped_tensor_num_tensors(input);
  NVTE_CHECK(
      column_ends && column_chunk_start >= 0 && column_chunk_start % 256 == 0,
      "Expected device full-expert Ends and a 256-row-aligned chunk origin");
  const auto source = grouped_field(input, kNVTEGroupedRowwiseData);
  const auto row = grouped_field(output, kNVTEGroupedRowwiseData);
  const auto row_sf = grouped_field(output, kNVTEGroupedRowwiseScaleInv);
  const auto col = grouped_field(output, kNVTEGroupedColumnwiseData);
  const auto col_sf = grouped_field(output, kNVTEGroupedColumnwiseScaleInv);
  const auto row_max = grouped_field(output, kNVTEGroupedAmax);
  const auto col_max = grouped_field(output, kNVTEGroupedColumnwiseAmax);
  const auto first = grouped_field(output, kNVTEGroupedFirstDims);
  const auto last = grouped_field(output, kNVTEGroupedLastDims);
  const auto offsets = grouped_field(output, kNVTEGroupedTensorOffsets);
  uint8_t swizzled = 0;
  nvte_get_grouped_tensor_param(output, kNVTEGroupedWithGEMMSwizzledScales,
                                &swizzled, sizeof(swizzled), nullptr);
  NVTE_CHECK(
      shape.ndim == 2 && shape.data[0] >= 256 && shape.data[0] % 256 == 0 &&
          shape.data[1] % 128 == 0 &&
          shape.data[0] * shape.data[1] <= INT32_MAX,
      "Isolated cast requires the frozen aligned, int32-local chunk geometry");
  NVTE_CHECK(groups > 0 && groups <= 64 && source.dtype == kNVTEBFloat16,
             "Expected BF16 grouped input with 1..64 experts");
  NVTE_CHECK(row.data_ptr && col.data_ptr && row_sf.data_ptr &&
                 col_sf.data_ptr && row_max.data_ptr && col_max.data_ptr &&
                 swizzled,
             "This finite specialization requires both row/column and "
             "GEMM-swizzled scales");
  NVTE_CHECK(first.data_ptr && offsets.data_ptr && !last.data_ptr &&
                 first.dtype == kNVTEInt64 && offsets.dtype == kNVTEInt64,
             "Expected unchanged varying-first-dimension grouped metadata");
  NVTE_CHECK(
      !quant_field<uint8_t>(quant_config, kNVTEQuantizationConfigUseFastMath),
      "The frozen recipe disables fast math");
  const auto hshape = nvte_tensor_shape(hadamard_matrix);
  NVTE_CHECK(nvte_tensor_type(hadamard_matrix) == kNVTEBFloat16 &&
                 hshape.ndim == 2 && hshape.data[0] == 16 &&
                 hshape.data[1] == 16,
             "Expected original BF16 signed-H16 tensor");
  const auto workspace =
      nvte_get_tensor_param(quant_workspace, kNVTERowwiseData);
  NVTE_CHECK(workspace.data_ptr,
             "Expected the original TE scheduler workspace");
  const bool stochastic = quant_field<uint8_t>(
      quant_config, kNVTEQuantizationConfigStochasticRounding);
  const size_t *rng_state = nullptr;
  if (stochastic) {
    auto tensor =
        quant_field<NVTETensor>(quant_config, kNVTEQuantizationConfigRNGState);
    const auto rshape = nvte_tensor_shape(tensor);
    NVTE_CHECK(nvte_tensor_type(tensor) == kNVTEInt64 && rshape.ndim == 1 &&
                   rshape.data[0] == 2,
               "Expected original seed/offset tensor");
    rng_state = reinterpret_cast<const size_t *>(nvte_tensor_data(tensor));
  }
  // No GPU->CPU metadata read and no new context/synchronization protocol.
  // The caller is the genuine TE cast on an already active PyTorch CUDA stream.
  const auto sm_count = transformer_engine::cuda::sm_count();
  using TA = cute::bfloat16_t;
  using TD = cutlass::float_e2m1_t;
  using SF = cutlass::float_ue4m3_t;
  TRANSFORMER_ENGINE_SWITCH_CONDITION(
      stochastic, Stochastic,
      detail::group_row_col_rht_gemm_ntt_w_sfc_graph_safe<
          Stochastic, true, true, true, TA, TA, TD, SF, TD, SF, false>(
          static_cast<int>(shape.data[0]), static_cast<int>(shape.data[1]),
          groups, detail::ShapeRepresentation::VARYING_FIRST_DIM,
          reinterpret_cast<const TA *>(source.data_ptr),
          reinterpret_cast<const TA *>(nvte_tensor_data(hadamard_matrix)),
          reinterpret_cast<TD *>(row.data_ptr),
          reinterpret_cast<SF *>(row_sf.data_ptr),
          reinterpret_cast<TD *>(col.data_ptr),
          reinterpret_cast<SF *>(col_sf.data_ptr),
          reinterpret_cast<float *>(row_max.data_ptr),
          reinterpret_cast<float *>(col_max.data_ptr),
          reinterpret_cast<const int64_t *>(offsets.data_ptr),
          reinterpret_cast<const int64_t *>(first.data_ptr), rng_state,
          reinterpret_cast<uint32_t *>(workspace.data_ptr), sm_count,
          column_ends, column_chunk_start, stream, 1024););
}
