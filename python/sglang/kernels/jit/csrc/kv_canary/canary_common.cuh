#pragma once

#include <sgl_kernel/utils.cuh>  // For SGL_DEVICE

#include "consts.cuh"
#include <climits>
#include <cstdint>

namespace sglang {

namespace canary {

// Device-side handle for one real-KV source; RealKvSource in kv_canary/verify.py states the layout.
struct RealKvSourceHandle {
  const uint8_t* tensor;      // raw uint8 byte pointer to the source tensor
  int64_t page_stride_bytes;  // tensor.stride(0) in bytes: one row per page
  // The five source parameters arrive as int32. Widen before multiplying offsets.
  int32_t segment_stride_bytes;  // between a slot's segments within its row
  int32_t page_size;
  int32_t token_stride_bytes;  // between consecutive slots of one segment
  int32_t read_bytes_per_segment;
  int32_t num_segments;
};

SGL_DEVICE_HOST uint64_t splitmix64(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

SGL_DEVICE_HOST uint64_t splitmix64_mix3(uint64_t a, uint64_t b, uint64_t c) {
  uint64_t h = splitmix64(a);
  h = splitmix64(h ^ b);
  h = splitmix64(h ^ c);
  return h;
}

// Combine 8 independent lane accumulators into one deterministic order-sensitive 64-bit hash.
SGL_DEVICE_HOST uint64_t real_kv_combine_lanes(
    uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5, uint64_t a6, uint64_t a7) {
  uint64_t acc = splitmix64(a0);
  acc = splitmix64(acc ^ a1);
  acc = splitmix64(acc ^ a2);
  acc = splitmix64(acc ^ a3);
  acc = splitmix64(acc ^ a4);
  acc = splitmix64(acc ^ a5);
  acc = splitmix64(acc ^ a6);
  acc = splitmix64(acc ^ a7);
  return acc;
}

// Folds slot_idx's bytes in one source using 8 independent splitmix64 lanes
// indexed by flat 8-byte word position (word_idx & 7) across segments, preserving
// exact layout invariance across NHD, HND, and vectorized_5d while unlocking
// 8-way ILP per thread and 8-lane warp parallelism in decode seal.
// Matches _compute_real_kv_hash_scalar in kv_canary/verify_ref.py.
SGL_DEVICE uint64_t real_kv_fold_one_source(const RealKvSourceHandle& src, int64_t slot_idx, RealKvHashMode mode) {
  const bool partial = mode == RealKvHashMode::kPartial;
  const int32_t num_segments = partial ? 1 : src.num_segments;
  const int64_t read_bytes = partial ? static_cast<int64_t>(16) : src.read_bytes_per_segment;
  const uint8_t* slot_bytes = (src.page_size == 1)
                                  ? (src.tensor + slot_idx * src.page_stride_bytes)
                                  : (src.tensor + (slot_idx / src.page_size) * src.page_stride_bytes +
                                     (slot_idx % src.page_size) * static_cast<int64_t>(src.token_stride_bytes));
  if (!partial && (read_bytes & 63) == 0) {
    uint64_t a0 = 0ULL, a1 = 0ULL, a2 = 0ULL, a3 = 0ULL;
    uint64_t a4 = 0ULL, a5 = 0ULL, a6 = 0ULL, a7 = 0ULL;
    for (int32_t segment = 0; segment < num_segments; ++segment) {
      const uint8_t* segment_bytes = slot_bytes + static_cast<int64_t>(segment) * src.segment_stride_bytes;
      // Issue loads for the next stripe while folding the current one.
      // The eight accumulator chains and the order within each stay unchanged.
#pragma unroll 2
      for (int64_t byte_offset = 0; byte_offset < read_bytes; byte_offset += 64) {
        const uint4* vp = reinterpret_cast<const uint4*>(segment_bytes + byte_offset);
        const uint4 v0 = __ldg(vp);
        const uint4 v1 = __ldg(vp + 1);
        const uint4 v2 = __ldg(vp + 2);
        const uint4 v3 = __ldg(vp + 3);
        a0 = splitmix64(a0 ^ (static_cast<uint64_t>(v0.x) | (static_cast<uint64_t>(v0.y) << 32)));
        a1 = splitmix64(a1 ^ (static_cast<uint64_t>(v0.z) | (static_cast<uint64_t>(v0.w) << 32)));
        a2 = splitmix64(a2 ^ (static_cast<uint64_t>(v1.x) | (static_cast<uint64_t>(v1.y) << 32)));
        a3 = splitmix64(a3 ^ (static_cast<uint64_t>(v1.z) | (static_cast<uint64_t>(v1.w) << 32)));
        a4 = splitmix64(a4 ^ (static_cast<uint64_t>(v2.x) | (static_cast<uint64_t>(v2.y) << 32)));
        a5 = splitmix64(a5 ^ (static_cast<uint64_t>(v2.z) | (static_cast<uint64_t>(v2.w) << 32)));
        a6 = splitmix64(a6 ^ (static_cast<uint64_t>(v3.x) | (static_cast<uint64_t>(v3.y) << 32)));
        a7 = splitmix64(a7 ^ (static_cast<uint64_t>(v3.z) | (static_cast<uint64_t>(v3.w) << 32)));
      }
    }
    return real_kv_combine_lanes(a0, a1, a2, a3, a4, a5, a6, a7);
  }

  uint64_t lanes[8] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
  uint32_t w_idx = 0u;
  for (int32_t segment = 0; segment < num_segments; ++segment) {
    const uint8_t* segment_bytes = slot_bytes + static_cast<int64_t>(segment) * src.segment_stride_bytes;
    for (int64_t byte_offset = 0; byte_offset < read_bytes; byte_offset += 16) {
      const uint4 vec = __ldg(reinterpret_cast<const uint4*>(segment_bytes + byte_offset));
      const uint64_t lo = static_cast<uint64_t>(vec.x) | (static_cast<uint64_t>(vec.y) << 32);
      const uint64_t hi = static_cast<uint64_t>(vec.z) | (static_cast<uint64_t>(vec.w) << 32);
      lanes[w_idx & 7u] = splitmix64(lanes[w_idx & 7u] ^ lo);
      ++w_idx;
      lanes[w_idx & 7u] = splitmix64(lanes[w_idx & 7u] ^ hi);
      ++w_idx;
    }
  }
  return real_kv_combine_lanes(lanes[0], lanes[1], lanes[2], lanes[3], lanes[4], lanes[5], lanes[6], lanes[7]);
}

// 8-lane warp-parallel variant called collaboratively by lanes t in [0, 8) with
// active mask 0xffu for 1-token-per-request decode sealing (coalesced 64B loads,
// 8x lower single-slot latency). Bit-exact with real_kv_fold_one_source.
SGL_DEVICE uint64_t
real_kv_fold_one_source_warp8(const RealKvSourceHandle& src, int64_t slot_idx, RealKvHashMode mode, uint32_t lane) {
  const bool partial = mode == RealKvHashMode::kPartial;
  const int32_t num_segments = partial ? 1 : src.num_segments;
  const int64_t read_bytes = partial ? static_cast<int64_t>(16) : src.read_bytes_per_segment;
  if (!partial && (read_bytes & 63) == 0) {
    const uint8_t* slot_bytes = (src.page_size == 1)
                                    ? (src.tensor + slot_idx * src.page_stride_bytes)
                                    : (src.tensor + (slot_idx / src.page_size) * src.page_stride_bytes +
                                       (slot_idx % src.page_size) * static_cast<int64_t>(src.token_stride_bytes));
    uint64_t lane_acc = 0ULL;
    for (int32_t segment = 0; segment < num_segments; ++segment) {
      const uint8_t* segment_bytes = slot_bytes + static_cast<int64_t>(segment) * src.segment_stride_bytes;
      for (int64_t byte_offset = 0; byte_offset < read_bytes; byte_offset += 64) {
        const uint64_t w = __ldg(reinterpret_cast<const uint64_t*>(segment_bytes + byte_offset) + lane);
        lane_acc = splitmix64(lane_acc ^ w);
      }
    }
    const unsigned long long lane_ull = static_cast<unsigned long long>(lane_acc);
    const uint64_t a0 = static_cast<uint64_t>(__shfl_sync(0xffu, lane_ull, 0));
    const uint64_t a1 = static_cast<uint64_t>(__shfl_sync(0xffu, lane_ull, 1));
    const uint64_t a2 = static_cast<uint64_t>(__shfl_sync(0xffu, lane_ull, 2));
    const uint64_t a3 = static_cast<uint64_t>(__shfl_sync(0xffu, lane_ull, 3));
    const uint64_t a4 = static_cast<uint64_t>(__shfl_sync(0xffu, lane_ull, 4));
    const uint64_t a5 = static_cast<uint64_t>(__shfl_sync(0xffu, lane_ull, 5));
    const uint64_t a6 = static_cast<uint64_t>(__shfl_sync(0xffu, lane_ull, 6));
    const uint64_t a7 = static_cast<uint64_t>(__shfl_sync(0xffu, lane_ull, 7));
    return real_kv_combine_lanes(a0, a1, a2, a3, a4, a5, a6, a7);
  }
  return lane == 0u ? real_kv_fold_one_source(src, slot_idx, mode) : 0ULL;
}

SGL_DEVICE uint64_t real_kv_fold_sources_warp8(
    const RealKvSourceHandle* sources, int num_sources, int64_t slot_idx, RealKvHashMode mode, uint32_t lane) {
  if (mode == RealKvHashMode::kNone || num_sources <= 0) {
    return 0ULL;
  }
  uint64_t acc = 0ULL;
  for (int s = 0; s < num_sources; ++s) {
    const uint64_t source_hash = real_kv_fold_one_source_warp8(sources[s], slot_idx, mode, lane);
    if (lane == 0u) {
      acc = splitmix64(acc ^ source_hash);
    }
  }
  return acc;
}

// Fold all configured real-KV sources for a given slot. Iterates sequentially and combines each source's
// contribution via acc = splitmix64(acc XOR source_hash); matches _compute_real_kv_hash_scalar in
// kv_canary/verify_ref.py. In OFF mode the function returns 0 unconditionally (the running real_kv_hash
// field is always 0).
SGL_DEVICE uint64_t
real_kv_fold_sources(const RealKvSourceHandle* sources, int num_sources, int64_t slot_idx, RealKvHashMode mode) {
  if (mode == RealKvHashMode::kNone || num_sources <= 0) {
    return 0ULL;
  }
  uint64_t acc = 0ULL;
  for (int s = 0; s < num_sources; ++s) {
    const uint64_t source_hash = real_kv_fold_one_source(sources[s], slot_idx, mode);
    acc = splitmix64(acc ^ source_hash);
  }
  return acc;
}

struct ViolationSink {
  int64_t* __restrict__ ring;
  int32_t* __restrict__ write_index;
  int32_t ring_capacity;
  int32_t kernel_kind;
};

struct ViolationRow {
  int64_t slot_idx;
  int64_t position;
  int64_t stored_token;
  int64_t expected_token;
  int64_t stored_chain_hash;
  int64_t expected_aux;
  int64_t fail_reason_bits;
};

SGL_DEVICE void record_violation(const ViolationSink& sink, const ViolationRow& row) {
  // Saturating 32-bit atomicCAS loop: never wrap past INT32_MAX and never form
  // a negative ring index. Preserves the int32* ABI and single-copy delayed
  // status layout.
  int32_t old = atomicCAS(sink.write_index, INT32_MAX, INT32_MAX);
  while (true) {
    if (old < 0 || old == INT32_MAX) {
      return;
    }
    const int32_t assumed = old;
    old = atomicCAS(sink.write_index, assumed, assumed + 1);
    if (old == assumed) {
      break;
    }
  }
  const int32_t seq = old;
  if (seq < sink.ring_capacity) {
    int64_t* dst = sink.ring + static_cast<int64_t>(seq) * kViolationFields;
    dst[kViolationFieldKernelKind] = static_cast<int64_t>(sink.kernel_kind);
    dst[kViolationFieldSlotIdx] = row.slot_idx;
    dst[kViolationFieldPosition] = row.position;
    dst[kViolationFieldStoredToken] = row.stored_token;
    dst[kViolationFieldExpectedToken] = row.expected_token;
    dst[kViolationFieldStoredChainHash] = row.stored_chain_hash;
    dst[kViolationFieldExpectedAux] = row.expected_aux;
    dst[kViolationFieldFailReasonBits] = row.fail_reason_bits;
    __threadfence_system();
  }
}

// Each label has the same fields. In token-major storage the stride includes
// the rest of the token entry. Packed pages use a single stride across slots.
struct LabelRows {
  uint8_t* base;
  int64_t page_size;
  int64_t page_stride_bytes;
  int64_t token_stride_bytes;
  bool paged;
};

SGL_DEVICE int64_t* label_row(const LabelRows& rows, int64_t slot_idx) {
  const int64_t offset = rows.paged ? (slot_idx / rows.page_size) * rows.page_stride_bytes +
                                          (slot_idx % rows.page_size) * rows.token_stride_bytes
                                    : slot_idx * rows.token_stride_bytes;
  return reinterpret_cast<int64_t*>(rows.base + offset);
}

SGL_DEVICE int64_t canary_load_field(const LabelRows& rows, int64_t slot_idx, int field) {
  return label_row(rows, slot_idx)[field];
}

SGL_DEVICE void canary_store_field(const LabelRows& rows, int64_t slot_idx, int field, int64_t value) {
  label_row(rows, slot_idx)[field] = value;
}

SGL_DEVICE uint64_t compute_slot_hash(const LabelRows& rows, int64_t source_slot_idx) {
  if (source_slot_idx < 0) {
    return splitmix64(kCanaryChainAnchor);
  }
  const int64_t* row = label_row(rows, source_slot_idx);
  const int64_t token = row[kCanaryFieldToken];
  const int64_t position = row[kCanaryFieldPosition];
  const int64_t prev_hash = row[kCanaryFieldPrevHash];
  return splitmix64_mix3(
      static_cast<uint64_t>(prev_hash), static_cast<uint64_t>(token), static_cast<uint64_t>(position));
}

}  // namespace canary

}  // namespace sglang
