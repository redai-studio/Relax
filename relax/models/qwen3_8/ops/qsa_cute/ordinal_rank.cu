// Copyright (c) 2026 Relax Authors. All Rights Reserved.

#include <climits>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>

struct RowStats {
  unsigned low, high;
  int count;
};

struct Combine {
  __device__ RowStats operator()(RowStats a, RowStats b) const {
    return {min(a.low, b.low), max(a.high, b.high), a.count + b.count};
  }
};

namespace exact_ordinal {
// Up to 1M tokens, four tokens per block. Invalid entries use a zero key.
constexpr int IdBits = 18;
constexpr unsigned IdMask = (1u << IdBits) - 1;
constexpr int Threads = 96;
constexpr int Items = 6;
constexpr int Capacity = Threads * Items;
constexpr int Requested = 512;
constexpr int Proposed = 544;
using Word = unsigned long long;
using NarrowSort = cub::BlockRadixSort<unsigned, Threads, Items, int>;
using WideSort = cub::BlockRadixSort<Word, Threads, Items>;
using Reduce = cub::BlockReduce<RowStats, Threads>;
using Scan = cub::BlockScan<int, Threads>;

__device__ unsigned ordinal(float stored) {
  const unsigned bits = __float_as_uint(stored);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}
__device__ Word ordered_key(unsigned score, int id) {
  return (Word(score) << IdBits) | (IdMask - unsigned(id));
}
__device__ int identifier(Word key) {
  return key ? int(IdMask - (key & IdMask)) : -1;
}

__global__ void order(const float *matrix, const int *hint, const int *lengths,
                      int *out, int ld) {
  const int row = blockIdx.x, lane = threadIdx.x, visible = lengths[row];
  const float *scores = matrix + static_cast<long long>(row) * ld;
  int *result = out + row * Requested;
  __shared__ union {
    NarrowSort::TempStorage narrow;
    WideSort::TempStorage wide;
    Reduce::TempStorage reduce;
    Scan::TempStorage scan;
  } scratch;
  __shared__ union {
    Word buffer[Requested];
    struct {
      unsigned keys[Capacity];
      int ids[Capacity];
    } sorted;
  } memory;
  __shared__ RowStats all;
  __shared__ unsigned kth;
  __shared__ int filled;
  unsigned score[Items], keys[Items];
  int ids[Items];
  Word wide[Items];
  RowStats s = {UINT_MAX, 0u, 0};
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int index = lane + i * Threads;
    int id = index < Proposed ? hint[row * Proposed + index] : -1;
    ids[i] = id >= 0 && id < visible ? id : -1;
    score[i] = ids[i] >= 0 ? ordinal(scores[id]) : 0;
    if (ids[i] >= 0) {
      s.low = min(s.low, score[i]);
      s.high = max(s.high, score[i]);
      ++s.count;
    }
  }
  RowStats aggregate = Reduce(scratch.reduce).Reduce(s, Combine{});
  if (lane == 0)
    all = aggregate;
  __syncthreads();
  if (all.count != min(visible, Proposed)) {
    // Incomplete proposals supply no cutoff. Merge 64 observed scores at a time
    // into exact Top-512.
    for (int j = lane; j < Requested; j += Threads)
      memory.buffer[j] = 0;
    __syncthreads();
    for (int start = 0; start < visible; start += Capacity - Requested) {
#pragma unroll
      for (int i = 0; i < Items; i++) {
        const int j = lane + i * Threads, id = start + j - Requested;
        wide[i] = j < Requested  ? memory.buffer[j]
                  : id < visible ? ordered_key(ordinal(scores[id]) + 1u, id)
                                 : 0;
      }
      WideSort(scratch.wide)
          .SortDescendingBlockedToStriped(wide, 0, 32 + IdBits);
#pragma unroll
      for (int i = 0; i < Items; i++)
        if (lane + i * Threads < Requested)
          memory.buffer[lane + i * Threads] = wide[i];
      __syncthreads();
    }
    for (int j = lane; j < Requested; j += Threads)
      result[j] = identifier(memory.buffer[j]);
    return;
  }
  const unsigned base = all.count ? all.low : 0u;
  const int bits = all.count ? 32 - __clz(all.high - base + 1u) : 1;
#pragma unroll
  for (int i = 0; i < Items; i++)
    keys[i] = ids[i] >= 0 ? score[i] - base + 1u : 0;
  NarrowSort(scratch.narrow).SortDescendingBlockedToStriped(keys, ids, 0, bits);
#pragma unroll
  for (int i = 0; i < Items; i++) {
    const int j = lane + i * Threads;
    memory.sorted.keys[j] = keys[i];
    memory.sorted.ids[j] = ids[i];
    if (j == Requested - 1)
      kth = keys[i];
  }
  __syncthreads();
  bool long_tie = false;
#pragma unroll
  for (int i = 0; i < Items; i++) {
    const int j = lane + i * Threads;
    if (j < Requested && keys[i] && j + 16 < Capacity &&
        memory.sorted.keys[j + 16] == keys[i])
      long_tie = true;
  }
  if (__syncthreads_or(long_tie)) {
#pragma unroll
    for (int i = 0; i < Items; i++)
      wide[i] = keys[i] ? ordered_key(keys[i], ids[i]) : 0;
    WideSort(scratch.wide)
        .SortDescendingBlockedToStriped(wide, 0, bits + IdBits);
#pragma unroll
    for (int i = 0; i < Items; i++)
      if (lane + i * Threads < Requested)
        result[lane + i * Threads] = identifier(wide[i]);
  } else {
#pragma unroll
    for (int i = 0; i < Items; i++) {
      const int j = lane + i * Threads;
      const unsigned v = keys[i];
      if (!v) {
        if (j < Requested)
          result[j] = -1;
        continue;
      }
      if (j >= Requested && v != kth)
        continue;
      int start = j;
      while (start > 0 && memory.sorted.keys[start - 1] == v)
        --start;
      int slot = start;
      for (int t = start; t < Capacity && memory.sorted.keys[t] == v; ++t)
        slot += memory.sorted.ids[t] < ids[i];
      if (slot < Requested)
        result[slot] = ids[i];
    }
  }
  __syncthreads();
  if (visible <= Proposed || kth != 1u)
    return;
  // All strictly higher scores are in the proposal. Replace the cutoff suffix
  // with the smallest matching IDs.
  if (lane == 0) {
    int j = 0;
    while (j < Requested && memory.sorted.keys[j] > kth)
      ++j;
    filled = j;
  }
  __syncthreads();
  for (int start = 0; start < visible && filled < Requested; start += Threads) {
    const int id = start + lane;
    int matches = int(id < visible && ordinal(scores[id]) == base), prefix,
        block_total;
    Scan(scratch.scan).ExclusiveSum(matches, prefix, block_total);
    const int slot = filled + prefix;
    if (matches && slot < Requested)
      result[slot] = id;
    __syncthreads();
    if (lane == 0)
      filled += block_total;
    __syncthreads();
  }
}
} // namespace exact_ordinal
extern "C" int ordinal_rank(const float *scores, const int *hints,
                            const int *lengths, int *out, int rows, int ld,
                            cudaStream_t stream) {
  if (ld > int(exact_ordinal::IdMask) + 1)
    return int(cudaErrorInvalidValue);
  exact_ordinal::order<<<rows, exact_ordinal::Threads, 0, stream>>>(
      scores, hints, lengths, out, ld);
  return int(cudaPeekAtLastError());
}

// At small visible widths, order the whole row in one block. Equal scores
// retain the original ID order.
namespace short_row {
constexpr int Threads = 128;
constexpr int TopK = 512;

template <int Items>
__global__ void order(const float *scores, const int *lengths, int *output,
                      int stride) {
  using Sort = cub::BlockRadixSort<unsigned, Threads, Items, int>;
  __shared__ typename Sort::TempStorage scratch;
  const int row = blockIdx.x;
  const int visible = lengths[row];
  const float *input = scores + static_cast<long long>(row) * stride;
  unsigned keys[Items];
  int ids[Items];
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    // CUB processes each thread's Items in blocked order before applying its
    // stable sort.
    const int id = threadIdx.x * Items + i;
    keys[i] = id < visible ? __float_as_uint(input[id]) + 1u : 0u;
    ids[i] = id < visible ? id : -1;
  }
  Sort(scratch).SortDescendingBlockedToStriped(keys, ids, 0, 31);
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int slot = threadIdx.x + i * Threads;
    if (slot < TopK)
      output[row * TopK + slot] = ids[i];
  }
}
} // namespace short_row

extern "C" int short_rank(const float *scores, const int *lengths, int *output,
                          int rows, int stride, int width,
                          cudaStream_t stream) {
  if (width <= 512)
    short_row::order<4><<<rows, short_row::Threads, 0, stream>>>(
        scores, lengths, output, stride);
  else if (width <= 1024)
    short_row::order<8><<<rows, short_row::Threads, 0, stream>>>(
        scores, lengths, output, stride);
  else if (width <= 2048)
    short_row::order<16><<<rows, short_row::Threads, 0, stream>>>(
        scores, lengths, output, stride);
  else
    return int(cudaErrorInvalidValue);
  return int(cudaPeekAtLastError());
}
