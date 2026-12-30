#pragma once

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/utils.cuh>  // For LaunchKernel, SGL_DEVICE

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "canary_bindings.cuh"
#include "canary_common.cuh"
#include "consts.cuh"
#include <cstdint>

namespace sglang {

namespace canary {

constexpr uint32_t kStateDigestBlockSize = 128;
constexpr uint32_t kStateFinalizeBlockSize = 32;
constexpr int32_t kStateSingleLaunchMaxEntries = 16;

// Only a disabled or padded graph lane has no submitted check. A live lane
// with a zero tag still contributes to the skipped count, even for slot 0.
constexpr int64_t kStateGraphPaddingSlot = INT64_MIN;

constexpr uint64_t kXxhPrime64_1 = 0x9E3779B185EBCA87ULL;
constexpr uint64_t kXxhPrime64_2 = 0xC2B2AE3D27D4EB4FULL;
constexpr uint64_t kXxhPrime64_3 = 0x165667B19E3779F9ULL;
constexpr uint64_t kXxhPrime64_4 = 0x85EBCA77C2B2AE63ULL;
constexpr uint64_t kXxhPrime64_5 = 0x27D4EB2F165667C5ULL;

SGL_DEVICE_HOST uint64_t xxh64_rotl(uint64_t x, int r) {
  return (x << r) | (x >> (64 - r));
}

SGL_DEVICE_HOST uint64_t xxh64_round(uint64_t acc, uint64_t input) {
  acc += input * kXxhPrime64_2;
  acc = xxh64_rotl(acc, 31);
  acc *= kXxhPrime64_1;
  return acc;
}

SGL_DEVICE_HOST uint64_t xxh64_merge_round(uint64_t acc, uint64_t val) {
  val = xxh64_round(0ULL, val);
  acc ^= val;
  acc = acc * kXxhPrime64_1 + kXxhPrime64_4;
  return acc;
}

SGL_DEVICE_HOST uint64_t xxh64_avalanche(uint64_t h) {
  h ^= h >> 33;
  h *= kXxhPrime64_2;
  h ^= h >> 29;
  h *= kXxhPrime64_3;
  h ^= h >> 32;
  return h;
}

SGL_DEVICE_HOST uint64_t
compute_state_prefix_tag_u64(uint64_t chain_hash, uint64_t seq_len, uint64_t domain_hash, uint64_t role_hash) {
  uint64_t h = xxh64_avalanche(chain_hash ^ kXxhPrime64_1);
  h = xxh64_merge_round(h, seq_len);
  h = xxh64_merge_round(h, domain_hash);
  h = xxh64_merge_round(h, role_hash);
  h = xxh64_avalanche(h);
  return (h == 0ULL || h == ~0ULL) ? 1ULL : h;
}

SGL_DEVICE uint64_t load_le64_safe(const uint8_t* ptr) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 7ULL) == 0ULL) {
    return *reinterpret_cast<const uint64_t*>(ptr);
  }
  uint64_t v = 0ULL;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(ptr[i]) << (8 * i);
  }
  return v;
}

struct StateDigestEntries {
  const int64_t* ptrs;
  const int64_t* slot_strides;
  const int64_t* item_bytes;
  const int64_t* meta_hashes;
  int32_t num_entries;
  uint64_t shard_layout_hash;
};

// Compute deterministic XXH64 digest for one (slot, entry/chunk) pair, bound to
// domain_seed and entry metadata. Uses 128 threads x 4-way ILP (512 independent
// lanes) with 128-bit streaming loads (__ldcs ulonglong2) and 4-warp register
// shuffle reduction (replacing the 128-step serial thread-0 fold) with exact
// byte-tail handling.
SGL_DEVICE uint64_t compute_entry_state_digest_block(
    const StateDigestEntries& entries, int32_t e, int64_t slot_idx, uint64_t domain_seed, uint64_t* s_lanes) {
  const uint32_t t = threadIdx.x;
  const uint64_t len = static_cast<uint64_t>(entries.item_bytes[e]);
  const uint64_t meta_hash = static_cast<uint64_t>(entries.meta_hashes[e]);
  const uint8_t* base =
      reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(entries.ptrs[e])) + slot_idx * entries.slot_strides[e];
  const uint64_t entry_seed = xxh64_avalanche(domain_seed ^ meta_hash ^ len);
  const uint64_t n_words = len >> 3;

  constexpr uint64_t kB = kStateDigestBlockSize;
  constexpr uint64_t kB2 = kB * 2;
  constexpr uint64_t kStep4 = kB * 4;
  const uint64_t t2 = static_cast<uint64_t>(t) << 1;
  uint64_t l0 = entry_seed + t2 * kXxhPrime64_1;
  uint64_t l1 = entry_seed + (t2 + 1ULL) * kXxhPrime64_1;
  uint64_t l2 = entry_seed + (kB2 + t2) * kXxhPrime64_1;
  uint64_t l3 = entry_seed + (kB2 + t2 + 1ULL) * kXxhPrime64_1;

  const uint64_t full_end = (n_words / kStep4) * kStep4;
  if ((reinterpret_cast<uintptr_t>(base) & 15ULL) == 0ULL) {
    const ulonglong2* vecs = reinterpret_cast<const ulonglong2*>(base);
    const uint64_t full_vecs = full_end >> 1;
    for (uint64_t v = 0; v < full_vecs; v += kB2) {
      const ulonglong2 p0 = __ldcs(&vecs[v + t]);
      const ulonglong2 p1 = __ldcs(&vecs[v + kB + t]);
      l0 = xxh64_round(l0, static_cast<uint64_t>(p0.x));
      l1 = xxh64_round(l1, static_cast<uint64_t>(p0.y));
      l2 = xxh64_round(l2, static_cast<uint64_t>(p1.x));
      l3 = xxh64_round(l3, static_cast<uint64_t>(p1.y));
    }
    if (full_end < n_words) {
      const uint64_t* words = reinterpret_cast<const uint64_t*>(base);
      if (full_end + t2 < n_words) {
        l0 = xxh64_round(l0, __ldcs(&words[full_end + t2]));
      }
      if (full_end + t2 + 1ULL < n_words) {
        l1 = xxh64_round(l1, __ldcs(&words[full_end + t2 + 1ULL]));
      }
      if (full_end + kB2 + t2 < n_words) {
        l2 = xxh64_round(l2, __ldcs(&words[full_end + kB2 + t2]));
      }
      if (full_end + kB2 + t2 + 1ULL < n_words) {
        l3 = xxh64_round(l3, __ldcs(&words[full_end + kB2 + t2 + 1ULL]));
      }
    }
  } else {
    for (uint64_t w = 0; w < full_end; w += kStep4) {
      l0 = xxh64_round(l0, load_le64_safe(base + ((w + t2) << 3)));
      l1 = xxh64_round(l1, load_le64_safe(base + ((w + t2 + 1ULL) << 3)));
      l2 = xxh64_round(l2, load_le64_safe(base + ((w + kB2 + t2) << 3)));
      l3 = xxh64_round(l3, load_le64_safe(base + ((w + kB2 + t2 + 1ULL) << 3)));
    }
    if (full_end + t2 < n_words) {
      l0 = xxh64_round(l0, load_le64_safe(base + ((full_end + t2) << 3)));
    }
    if (full_end + t2 + 1ULL < n_words) {
      l1 = xxh64_round(l1, load_le64_safe(base + ((full_end + t2 + 1ULL) << 3)));
    }
    if (full_end + kB2 + t2 < n_words) {
      l2 = xxh64_round(l2, load_le64_safe(base + ((full_end + kB2 + t2) << 3)));
    }
    if (full_end + kB2 + t2 + 1ULL < n_words) {
      l3 = xxh64_round(l3, load_le64_safe(base + ((full_end + kB2 + t2 + 1ULL) << 3)));
    }
  }

  uint64_t m = xxh64_avalanche(l0);
  m = xxh64_merge_round(m, xxh64_avalanche(l1));
  m = xxh64_merge_round(m, xxh64_avalanche(l2));
  m = xxh64_merge_round(m, xxh64_avalanche(l3));
  // Position-bound per-thread avalanche so 4-warp XOR shuffle reduction stays
  // strictly order-sensitive across all 128 threads.
  uint64_t lane_val = xxh64_avalanche(xxh64_round(static_cast<uint64_t>(t + 1u) * kXxhPrime64_2, xxh64_avalanche(m)));
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const unsigned long long peer = __shfl_xor_sync(0xFFFFFFFFu, static_cast<unsigned long long>(lane_val), offset);
    lane_val ^= static_cast<uint64_t>(peer);
  }
  if ((t & 31u) == 0u) {
    s_lanes[t >> 5] = lane_val;
  }
  __syncthreads();

  if (t == 0) {
    uint64_t entry_acc = entry_seed + len * kXxhPrime64_5;
#pragma unroll
    for (uint32_t w_idx = 0; w_idx < (kStateDigestBlockSize >> 5); ++w_idx) {
      entry_acc ^= s_lanes[w_idx];
      entry_acc = entry_acc * kXxhPrime64_1 + kXxhPrime64_4;
    }
    const uint64_t tail_offset = n_words << 3;
    const uint64_t tail_len = len & 7ULL;
    for (uint64_t i = 0; i < tail_len; ++i) {
      entry_acc ^= static_cast<uint64_t>(base[tail_offset + i]) * kXxhPrime64_5;
      entry_acc = xxh64_rotl(entry_acc, 11) * kXxhPrime64_1;
    }
    return xxh64_avalanche(entry_acc);
  }
  return 0ULL;
}

SGL_DEVICE uint64_t fold_entry_digests_u64(
    const uint64_t* row_premixed, int32_t num_entries, uint64_t expected_prefix_tag, uint64_t shard_layout_hash) {
  const uint64_t domain_seed =
      xxh64_avalanche(expected_prefix_tag ^ (shard_layout_hash * kXxhPrime64_2) ^ kXxhPrime64_3);
  uint64_t slot_acc = domain_seed + static_cast<uint64_t>(num_entries) * kXxhPrime64_5;
  for (int32_t e = 0; e < num_entries; ++e) {
    slot_acc ^= row_premixed[e];
    slot_acc = slot_acc * kXxhPrime64_1 + kXxhPrime64_4;
  }
  return xxh64_avalanche(slot_acc ^ expected_prefix_tag ^ shard_layout_hash);
}

// Coalesced 128-thread L2-bypassing (__ldcg) tile loader + thread-0 sequential
// fold from shared memory. Bit-exact with fold_entry_digests_u64 while avoiding
// serial global load stalls on high-entry models (e.g. 288-340 chunks) and
// ensuring cross-CTA visibility after __threadfence().
SGL_DEVICE uint64_t fold_entry_digests_block_u64(
    const uint64_t* row_premixed,
    int32_t num_entries,
    uint64_t expected_prefix_tag,
    uint64_t shard_layout_hash,
    uint64_t* s_buf) {
  const uint32_t t = threadIdx.x;
  const uint64_t domain_seed =
      xxh64_avalanche(expected_prefix_tag ^ (shard_layout_hash * kXxhPrime64_2) ^ kXxhPrime64_3);
  uint64_t slot_acc = domain_seed + static_cast<uint64_t>(num_entries) * kXxhPrime64_5;
  for (int32_t base = 0; base < num_entries; base += static_cast<int32_t>(kStateDigestBlockSize)) {
    const int32_t rem = num_entries - base;
    const int32_t tile_len =
        rem < static_cast<int32_t>(kStateDigestBlockSize) ? rem : static_cast<int32_t>(kStateDigestBlockSize);
    if (static_cast<int32_t>(t) < tile_len) {
      s_buf[t] = __ldcg(row_premixed + base + t);
    }
    __syncthreads();
    if (t == 0) {
      for (int32_t i = 0; i < tile_len; ++i) {
        slot_acc ^= s_buf[i];
        slot_acc = slot_acc * kXxhPrime64_1 + kXxhPrime64_4;
      }
    }
    __syncthreads();
  }
  if (t == 0) {
    return xxh64_avalanche(slot_acc ^ expected_prefix_tag ^ shard_layout_hash);
  }
  return 0ULL;
}

struct StateEntryDigestParams {
  int64_t num_record_slots;
  const int64_t* slots;
  const int64_t* expected_prefix_tags;
  int32_t num_slots;
  StateDigestEntries entries;
  uint64_t* entry_digests;
};

// Stage 1: one 128-thread block per (submitted row b, entry e).
// Independently guards inactive, missing-evidence, and out-of-bounds slots
// BEFORE any state tensor pointer arithmetic or load.
__global__ __launch_bounds__(kStateDigestBlockSize, 8) void state_canary_entry_digest_kernel(
    const StateEntryDigestParams __grid_constant__ p) {
  __shared__ uint64_t s_lanes[kStateDigestBlockSize];
  const int32_t e = static_cast<int32_t>(blockIdx.x);
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  if (e >= p.entries.num_entries || b >= p.num_slots) {
    return;
  }
  const int64_t slot = p.slots[b];
  const int64_t expected_tag_signed = p.expected_prefix_tags[b];
  if (expected_tag_signed == 0 || expected_tag_signed == kStateTagMissingEvidence || slot <= 0 ||
      slot >= p.num_record_slots) {
    return;
  }
  const uint64_t expected_tag = static_cast<uint64_t>(expected_tag_signed);
  const uint64_t domain_seed =
      xxh64_avalanche(expected_tag ^ (p.entries.shard_layout_hash * kXxhPrime64_2) ^ kXxhPrime64_3);
  const uint64_t entry_acc = compute_entry_state_digest_block(p.entries, e, slot, domain_seed, s_lanes);
  if (threadIdx.x == 0) {
    p.entry_digests[static_cast<int64_t>(b) * p.entries.num_entries + e] = xxh64_round(0ULL, entry_acc);
  }
}

struct StateSealParams {
  int64_t* records;
  int64_t num_record_slots;
  const int64_t* slots;
  const int64_t* expected_prefix_tags;
  int32_t num_slots;
  int32_t num_entries;
  uint64_t shard_layout_hash;
  const uint64_t* entry_digests;
  ViolationSink violation_sink;
  bool has_violation_sink;
  int64_t* sealed_counter;
};

__global__ __launch_bounds__(kStateDigestBlockSize, 8) void state_canary_seal_finalize_kernel(
    const StateSealParams __grid_constant__ p) {
  __shared__ uint64_t s_buf[kStateDigestBlockSize];
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= p.num_slots) {
    return;
  }
  const int64_t slot = p.slots[b];
  const int64_t expected_tag_signed = p.expected_prefix_tags[b];
  if (expected_tag_signed == 0) {
    return;
  }
  if (expected_tag_signed == kStateTagMissingEvidence || slot <= 0 || slot >= p.num_record_slots) {
    if (threadIdx.x == 0) {
      if (expected_tag_signed == kStateTagMissingEvidence) {
        if (slot > 0 && slot < p.num_record_slots) {
          int64_t* dst = p.records + slot * kStateCanaryFieldsPerSlot;
          dst[kStateCanaryFieldPrefixTag] = 0;
          dst[kStateCanaryFieldDigest] = 0;
        }
        if (p.has_violation_sink) {
          record_violation(
              p.violation_sink,
              ViolationRow{
                  /* slot_idx = */ slot,
                  /* position = */ -1,
                  /* stored_token = */ 0,
                  /* expected_token = */ kStateTagMissingEvidence,
                  /* stored_chain_hash = */ 0,
                  /* expected_aux = */ 0,
                  /* fail_reason_bits = */ static_cast<int64_t>(FailReason::kStateMissing),
              });
        }
      } else if (p.has_violation_sink) {
        record_violation(
            p.violation_sink,
            ViolationRow{
                /* slot_idx = */ slot,
                /* position = */ -1,
                /* stored_token = */ 0,
                /* expected_token = */ expected_tag_signed,
                /* stored_chain_hash = */ 0,
                /* expected_aux = */ 0,
                /* fail_reason_bits = */ static_cast<int64_t>(FailReason::kStateInvalidSlot),
            });
      }
    }
    return;
  }
  const uint64_t expected_tag = static_cast<uint64_t>(expected_tag_signed);
  const uint64_t* row_digests = p.entry_digests + static_cast<int64_t>(b) * p.num_entries;
  const uint64_t digest =
      fold_entry_digests_block_u64(row_digests, p.num_entries, expected_tag, p.shard_layout_hash, s_buf);
  if (threadIdx.x == 0) {
    int64_t* dst = p.records + slot * kStateCanaryFieldsPerSlot;
    dst[kStateCanaryFieldPrefixTag] = expected_tag_signed;
    dst[kStateCanaryFieldDigest] = static_cast<int64_t>(digest);
    if (p.sealed_counter != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(p.sealed_counter), 1ULL);
    }
  }
}

struct StateVerifyParams {
  const int64_t* records;
  int64_t num_record_slots;
  const int64_t* slots;
  const int64_t* expected_prefix_tags;
  int32_t num_slots;
  int32_t num_entries;
  uint64_t shard_layout_hash;
  const uint64_t* entry_digests;
  int64_t* out_fail_bits;
  int64_t* out_stored_tags;
  int64_t* out_stored_digests;
  int64_t* out_actual_digests;
  ViolationSink violation_sink;
  bool has_violation_sink;
  int64_t* verified_counter;
  int64_t* kernel_run_counter;
  int64_t* async_outcomes_row;
};

// Strictly read-only on records and state tensors. Always computes actual_digest
// using expected_prefix_tags[b] (never records[slot, 0]).
__global__ __launch_bounds__(kStateDigestBlockSize, 8) void state_canary_verify_finalize_kernel(
    const StateVerifyParams __grid_constant__ p) {
  __shared__ uint64_t s_buf[kStateDigestBlockSize];
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b == 0 && threadIdx.x == 0 && p.kernel_run_counter != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(p.kernel_run_counter), 1ULL);
  }
  if (b >= p.num_slots) {
    return;
  }
  const int64_t slot = p.slots[b];
  const int64_t expected_tag_signed = p.expected_prefix_tags[b];
  if (expected_tag_signed == 0 || expected_tag_signed == kStateTagMissingEvidence || slot <= 0 ||
      slot >= p.num_record_slots) {
    if (threadIdx.x == 0) {
      if (expected_tag_signed == 0) {
        if (p.out_fail_bits != nullptr) {
          p.out_fail_bits[b] = 0;
        }
        if (p.out_stored_tags != nullptr) {
          p.out_stored_tags[b] = 0;
          p.out_stored_digests[b] = 0;
          p.out_actual_digests[b] = 0;
        }
        if (p.async_outcomes_row != nullptr && slot != kStateGraphPaddingSlot) {
          atomicAdd(reinterpret_cast<unsigned long long*>(p.async_outcomes_row + 2), 1ULL);
        }
      } else {
        const int64_t fail = (expected_tag_signed == kStateTagMissingEvidence)
                                 ? static_cast<int64_t>(FailReason::kStateMissing)
                                 : static_cast<int64_t>(FailReason::kStateInvalidSlot);
        if (p.out_fail_bits != nullptr) {
          p.out_fail_bits[b] = fail;
        }
        if (p.out_stored_tags != nullptr) {
          p.out_stored_tags[b] = 0;
          p.out_stored_digests[b] = 0;
          p.out_actual_digests[b] = 0;
        }
        if (p.async_outcomes_row != nullptr) {
          atomicAdd(reinterpret_cast<unsigned long long*>(p.async_outcomes_row + 1), 1ULL);
        }
        if (p.has_violation_sink) {
          record_violation(
              p.violation_sink,
              ViolationRow{
                  /* slot_idx = */ slot,
                  /* position = */ 0,
                  /* stored_token = */ 0,
                  /* expected_token = */ expected_tag_signed,
                  /* stored_chain_hash = */ 0,
                  /* expected_aux = */ 0,
                  /* fail_reason_bits = */ fail,
              });
        }
      }
    }
    return;
  }

  const uint64_t expected_tag = static_cast<uint64_t>(expected_tag_signed);
  const uint64_t* row_digests = p.entry_digests + static_cast<int64_t>(b) * p.num_entries;
  const uint64_t actual_digest =
      fold_entry_digests_block_u64(row_digests, p.num_entries, expected_tag, p.shard_layout_hash, s_buf);
  if (threadIdx.x == 0) {
    const int64_t* src = p.records + slot * kStateCanaryFieldsPerSlot;
    const int64_t stored_tag = src[kStateCanaryFieldPrefixTag];
    const int64_t stored_digest = src[kStateCanaryFieldDigest];
    const int64_t actual_digest_signed = static_cast<int64_t>(actual_digest);

    FailReason fail_bits{};
    if (stored_tag == 0) {
      fail_bits |= FailReason::kStateMissing;
    } else {
      if (stored_tag != expected_tag_signed) {
        fail_bits |= FailReason::kStatePrefixMismatch;
      }
      if (stored_digest != actual_digest_signed) {
        fail_bits |= FailReason::kStateDigestMismatch;
      }
    }
    const int64_t fail_int = static_cast<int64_t>(fail_bits);
    if (p.out_fail_bits != nullptr) {
      p.out_fail_bits[b] = fail_int;
    }
    if (p.out_stored_tags != nullptr) {
      p.out_stored_tags[b] = stored_tag;
      p.out_stored_digests[b] = stored_digest;
      p.out_actual_digests[b] = actual_digest_signed;
    }
    if (p.verified_counter != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(p.verified_counter), 1ULL);
    }
    if (p.async_outcomes_row != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(p.async_outcomes_row + (fail_int != 0 ? 1 : 0)), 1ULL);
    }
    if (fail_int != 0 && p.has_violation_sink) {
      record_violation(
          p.violation_sink,
          ViolationRow{
              /* slot_idx = */ slot,
              /* position = */ 0,
              /* stored_token = */ stored_tag,
              /* expected_token = */ expected_tag_signed,
              /* stored_chain_hash = */ stored_digest,
              /* expected_aux = */ actual_digest_signed,
              /* fail_reason_bits = */ fail_int,
          });
    }
  }
}

struct StateSealFusedParams {
  int64_t* records;
  int64_t num_record_slots;
  const int64_t* slots;
  const int64_t* expected_prefix_tags;
  int32_t num_slots;
  StateDigestEntries entries;
  uint64_t* entry_digests;
  uint32_t* slot_done;
  ViolationSink violation_sink;
  bool has_violation_sink;
  int64_t* sealed_counter;
};

// Lean single-launch multi-CTA state seal with last-CTA atomic completion
// finalize (matches state_canary_verify_fused_kernel register footprint and
// occupancy; post-tags are precomputed once in prepare_graph_decode).
__global__ __launch_bounds__(kStateDigestBlockSize, 8) void state_canary_seal_fused_kernel(
    const StateSealFusedParams __grid_constant__ p) {
  __shared__ uint64_t s_lanes[kStateDigestBlockSize];
  __shared__ uint32_t s_is_last;

  const int32_t e = static_cast<int32_t>(blockIdx.x);
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  if (e >= p.entries.num_entries || b >= p.num_slots) {
    return;
  }

  const int64_t slot = p.slots[b];
  const int64_t expected_tag_signed = p.expected_prefix_tags[b];
  const bool valid_active =
      (expected_tag_signed != 0 && expected_tag_signed != kStateTagMissingEvidence && slot > 0 &&
       slot < p.num_record_slots);

  if (valid_active) {
    const uint64_t expected_tag = static_cast<uint64_t>(expected_tag_signed);
    const uint64_t domain_seed =
        xxh64_avalanche(expected_tag ^ (p.entries.shard_layout_hash * kXxhPrime64_2) ^ kXxhPrime64_3);
    const uint64_t entry_acc = compute_entry_state_digest_block(p.entries, e, slot, domain_seed, s_lanes);
    if (threadIdx.x == 0) {
      p.entry_digests[static_cast<int64_t>(b) * p.entries.num_entries + e] = xxh64_round(0ULL, entry_acc);
    }
  }

  if (threadIdx.x == 0) {
    if (valid_active) {
      __threadfence();
    }
    const uint32_t done = atomicAdd(&p.slot_done[b], 1u) + 1u;
    const bool last = (done == static_cast<uint32_t>(p.entries.num_entries));
    if (last) {
      p.slot_done[b] = 0u;
    }
    s_is_last = last ? 1u : 0u;
  }
  __syncthreads();
  if (!s_is_last) {
    return;
  }

  if (expected_tag_signed == 0) {
    return;
  }
  if (!valid_active) {
    if (threadIdx.x == 0) {
      if (expected_tag_signed == kStateTagMissingEvidence) {
        if (slot > 0 && slot < p.num_record_slots) {
          int64_t* dst = p.records + slot * kStateCanaryFieldsPerSlot;
          dst[kStateCanaryFieldPrefixTag] = 0;
          dst[kStateCanaryFieldDigest] = 0;
        }
        if (p.has_violation_sink) {
          record_violation(
              p.violation_sink,
              ViolationRow{
                  /* slot_idx = */ slot,
                  /* position = */ -1,
                  /* stored_token = */ 0,
                  /* expected_token = */ kStateTagMissingEvidence,
                  /* stored_chain_hash = */ 0,
                  /* expected_aux = */ 0,
                  /* fail_reason_bits = */ static_cast<int64_t>(FailReason::kStateMissing),
              });
        }
      } else if (p.has_violation_sink) {
        record_violation(
            p.violation_sink,
            ViolationRow{
                /* slot_idx = */ slot,
                /* position = */ -1,
                /* stored_token = */ 0,
                /* expected_token = */ expected_tag_signed,
                /* stored_chain_hash = */ 0,
                /* expected_aux = */ 0,
                /* fail_reason_bits = */ static_cast<int64_t>(FailReason::kStateInvalidSlot),
            });
      }
    }
    return;
  }

  const uint64_t expected_tag = static_cast<uint64_t>(expected_tag_signed);
  const uint64_t* row_digests = p.entry_digests + static_cast<int64_t>(b) * p.entries.num_entries;
  const uint64_t digest = fold_entry_digests_block_u64(
      row_digests, p.entries.num_entries, expected_tag, p.entries.shard_layout_hash, s_lanes);
  if (threadIdx.x == 0) {
    int64_t* dst = p.records + slot * kStateCanaryFieldsPerSlot;
    dst[kStateCanaryFieldPrefixTag] = expected_tag_signed;
    dst[kStateCanaryFieldDigest] = static_cast<int64_t>(digest);
    if (p.sealed_counter != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(p.sealed_counter), 1ULL);
    }
  }
}

struct StateVerifyFusedParams {
  const int64_t* records;
  int64_t num_record_slots;
  const int64_t* slots;
  const int64_t* expected_prefix_tags;
  int32_t num_slots;
  StateDigestEntries entries;
  uint64_t* entry_digests;
  uint32_t* slot_done;
  int64_t* out_fail_bits;
  int64_t* out_stored_tags;
  int64_t* out_stored_digests;
  int64_t* out_actual_digests;
  ViolationSink violation_sink;
  bool has_violation_sink;
  int64_t* verified_counter;
  int64_t* kernel_run_counter;
  int64_t* async_outcomes_row;
};

// Single-launch multi-CTA read-only state verification with last-CTA atomic
// completion finalize (eliminates separate verify_finalize launch).
__global__ __launch_bounds__(kStateDigestBlockSize, 8) void state_canary_verify_fused_kernel(
    const StateVerifyFusedParams __grid_constant__ p) {
  __shared__ uint64_t s_lanes[kStateDigestBlockSize];
  __shared__ uint32_t s_is_last;

  const int32_t e = static_cast<int32_t>(blockIdx.x);
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  if (b == 0 && e == 0 && threadIdx.x == 0 && p.kernel_run_counter != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(p.kernel_run_counter), 1ULL);
  }
  if (e >= p.entries.num_entries || b >= p.num_slots) {
    return;
  }

  const int64_t slot = p.slots[b];
  const int64_t expected_tag_signed = p.expected_prefix_tags[b];
  const bool valid_active =
      (expected_tag_signed != 0 && expected_tag_signed != kStateTagMissingEvidence && slot > 0 &&
       slot < p.num_record_slots);

  if (valid_active) {
    const uint64_t expected_tag = static_cast<uint64_t>(expected_tag_signed);
    const uint64_t domain_seed =
        xxh64_avalanche(expected_tag ^ (p.entries.shard_layout_hash * kXxhPrime64_2) ^ kXxhPrime64_3);
    const uint64_t entry_acc = compute_entry_state_digest_block(p.entries, e, slot, domain_seed, s_lanes);
    if (threadIdx.x == 0) {
      p.entry_digests[static_cast<int64_t>(b) * p.entries.num_entries + e] = xxh64_round(0ULL, entry_acc);
    }
  }

  if (threadIdx.x == 0) {
    if (valid_active) {
      __threadfence();
    }
    const uint32_t done = atomicAdd(&p.slot_done[b], 1u) + 1u;
    const bool last = (done == static_cast<uint32_t>(p.entries.num_entries));
    if (last) {
      p.slot_done[b] = 0u;
    }
    s_is_last = last ? 1u : 0u;
  }
  __syncthreads();
  if (!s_is_last) {
    return;
  }

  if (!valid_active) {
    if (threadIdx.x == 0) {
      if (expected_tag_signed == 0) {
        if (p.out_fail_bits != nullptr) {
          p.out_fail_bits[b] = 0;
        }
        if (p.out_stored_tags != nullptr) {
          p.out_stored_tags[b] = 0;
          p.out_stored_digests[b] = 0;
          p.out_actual_digests[b] = 0;
        }
        if (p.async_outcomes_row != nullptr && slot != kStateGraphPaddingSlot) {
          atomicAdd(reinterpret_cast<unsigned long long*>(p.async_outcomes_row + 2), 1ULL);
        }
      } else {
        const int64_t fail = (expected_tag_signed == kStateTagMissingEvidence)
                                 ? static_cast<int64_t>(FailReason::kStateMissing)
                                 : static_cast<int64_t>(FailReason::kStateInvalidSlot);
        if (p.out_fail_bits != nullptr) {
          p.out_fail_bits[b] = fail;
        }
        if (p.out_stored_tags != nullptr) {
          p.out_stored_tags[b] = 0;
          p.out_stored_digests[b] = 0;
          p.out_actual_digests[b] = 0;
        }
        if (p.async_outcomes_row != nullptr) {
          atomicAdd(reinterpret_cast<unsigned long long*>(p.async_outcomes_row + 1), 1ULL);
        }
        if (p.has_violation_sink) {
          record_violation(
              p.violation_sink,
              ViolationRow{
                  /* slot_idx = */ slot,
                  /* position = */ 0,
                  /* stored_token = */ 0,
                  /* expected_token = */ expected_tag_signed,
                  /* stored_chain_hash = */ 0,
                  /* expected_aux = */ 0,
                  /* fail_reason_bits = */ fail,
              });
        }
      }
    }
    return;
  }

  const uint64_t expected_tag = static_cast<uint64_t>(expected_tag_signed);
  const uint64_t* row_digests = p.entry_digests + static_cast<int64_t>(b) * p.entries.num_entries;
  const uint64_t actual_digest = fold_entry_digests_block_u64(
      row_digests, p.entries.num_entries, expected_tag, p.entries.shard_layout_hash, s_lanes);
  if (threadIdx.x == 0) {
    const int64_t* src = p.records + slot * kStateCanaryFieldsPerSlot;
    const int64_t stored_tag = src[kStateCanaryFieldPrefixTag];
    const int64_t stored_digest = src[kStateCanaryFieldDigest];
    const int64_t actual_digest_signed = static_cast<int64_t>(actual_digest);
    FailReason fail_bits{};
    if (stored_tag == 0) {
      fail_bits |= FailReason::kStateMissing;
    } else {
      if (stored_tag != expected_tag_signed) {
        fail_bits |= FailReason::kStatePrefixMismatch;
      }
      if (stored_digest != actual_digest_signed) {
        fail_bits |= FailReason::kStateDigestMismatch;
      }
    }
    const int64_t fail_int = static_cast<int64_t>(fail_bits);
    if (p.out_fail_bits != nullptr) {
      p.out_fail_bits[b] = fail_int;
    }
    if (p.out_stored_tags != nullptr) {
      p.out_stored_tags[b] = stored_tag;
      p.out_stored_digests[b] = stored_digest;
      p.out_actual_digests[b] = actual_digest_signed;
    }
    if (p.verified_counter != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(p.verified_counter), 1ULL);
    }
    if (p.async_outcomes_row != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(p.async_outcomes_row + (fail_int != 0 ? 1 : 0)), 1ULL);
    }
    if (fail_int != 0 && p.has_violation_sink) {
      record_violation(
          p.violation_sink,
          ViolationRow{
              /* slot_idx = */ slot,
              /* position = */ 0,
              /* stored_token = */ stored_tag,
              /* expected_token = */ expected_tag_signed,
              /* stored_chain_hash = */ stored_digest,
              /* expected_aux = */ actual_digest_signed,
              /* fail_reason_bits = */ fail_int,
          });
    }
  }
}

struct DeriveTagsFromLabelsParams {
  LabelRows labels;
  int64_t num_label_slots;
  const int64_t* kv_slots;
  const int64_t* seq_lens;
  const int64_t* domain_hashes;
  const uint8_t* active_mask;
  const int32_t* enable_flag;
  uint64_t role_hash;
  int64_t* out_tags;
  int32_t num_lanes;
};

// Derives state prefix tags on GPU from full-band KV canary labels at the
// boundary token slot kv_slots[b] without a host sync.
__global__ void state_canary_derive_tags_from_labels_kernel(const DeriveTagsFromLabelsParams __grid_constant__ p) {
  const int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (b >= p.num_lanes) {
    return;
  }
  if (p.enable_flag != nullptr && p.enable_flag[0] == 0) {
    p.out_tags[b] = 0;
    return;
  }
  if (p.active_mask != nullptr && p.active_mask[b] == 0) {
    p.out_tags[b] = 0;
    return;
  }
  const int64_t seq_len = p.seq_lens[b];
  const int64_t kv_slot = p.kv_slots[b];
  if (seq_len <= 0) {
    p.out_tags[b] = 0;
    return;
  }
  if (kv_slot <= 0 || kv_slot >= p.num_label_slots) {
    p.out_tags[b] = kStateTagMissingEvidence;
    return;
  }
  const uint64_t chain_hash = compute_slot_hash(p.labels, kv_slot);
  const uint64_t tag = compute_state_prefix_tag_u64(
      chain_hash, static_cast<uint64_t>(seq_len), static_cast<uint64_t>(p.domain_hashes[b]), p.role_hash);
  p.out_tags[b] = static_cast<int64_t>(tag);
}

struct StateSealSingleParams {
  int64_t* records;
  int64_t num_record_slots;
  const int64_t* slots;
  const int64_t* expected_prefix_tags;
  int32_t num_slots;
  StateDigestEntries entries;
  ViolationSink violation_sink;
  bool has_violation_sink;
  int64_t* sealed_counter;
};

__global__ __launch_bounds__(kStateDigestBlockSize, 4) void state_canary_seal_single_launch_kernel(
    const StateSealSingleParams __grid_constant__ p) {
  __shared__ uint64_t s_lanes[kStateDigestBlockSize];
  __shared__ uint64_t s_entry_digests[kStateSingleLaunchMaxEntries];
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= p.num_slots) {
    return;
  }
  const int64_t slot = p.slots[b];
  const int64_t expected_tag_signed = p.expected_prefix_tags[b];
  if (expected_tag_signed == 0) {
    return;
  }
  if (expected_tag_signed == kStateTagMissingEvidence || slot <= 0 || slot >= p.num_record_slots) {
    if (threadIdx.x == 0) {
      if (expected_tag_signed == kStateTagMissingEvidence) {
        if (slot > 0 && slot < p.num_record_slots) {
          int64_t* dst = p.records + slot * kStateCanaryFieldsPerSlot;
          dst[kStateCanaryFieldPrefixTag] = 0;
          dst[kStateCanaryFieldDigest] = 0;
        }
        if (p.has_violation_sink) {
          record_violation(
              p.violation_sink,
              ViolationRow{
                  /* slot_idx = */ slot,
                  /* position = */ -1,
                  /* stored_token = */ 0,
                  /* expected_token = */ kStateTagMissingEvidence,
                  /* stored_chain_hash = */ 0,
                  /* expected_aux = */ 0,
                  /* fail_reason_bits = */ static_cast<int64_t>(FailReason::kStateMissing),
              });
        }
      } else if (p.has_violation_sink) {
        record_violation(
            p.violation_sink,
            ViolationRow{
                /* slot_idx = */ slot,
                /* position = */ -1,
                /* stored_token = */ 0,
                /* expected_token = */ expected_tag_signed,
                /* stored_chain_hash = */ 0,
                /* expected_aux = */ 0,
                /* fail_reason_bits = */ static_cast<int64_t>(FailReason::kStateInvalidSlot),
            });
      }
    }
    return;
  }
  const uint64_t expected_tag = static_cast<uint64_t>(expected_tag_signed);
  const uint64_t domain_seed =
      xxh64_avalanche(expected_tag ^ (p.entries.shard_layout_hash * kXxhPrime64_2) ^ kXxhPrime64_3);
  for (int32_t e = 0; e < p.entries.num_entries; ++e) {
    const uint64_t entry_acc = compute_entry_state_digest_block(p.entries, e, slot, domain_seed, s_lanes);
    if (threadIdx.x == 0) {
      s_entry_digests[e] = xxh64_round(0ULL, entry_acc);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const uint64_t digest =
        fold_entry_digests_u64(s_entry_digests, p.entries.num_entries, expected_tag, p.entries.shard_layout_hash);
    int64_t* dst = p.records + slot * kStateCanaryFieldsPerSlot;
    dst[kStateCanaryFieldPrefixTag] = expected_tag_signed;
    dst[kStateCanaryFieldDigest] = static_cast<int64_t>(digest);
    if (p.sealed_counter != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(p.sealed_counter), 1ULL);
    }
  }
}

struct StateVerifySingleParams {
  const int64_t* records;
  int64_t num_record_slots;
  const int64_t* slots;
  const int64_t* expected_prefix_tags;
  int32_t num_slots;
  StateDigestEntries entries;
  int64_t* out_fail_bits;
  int64_t* out_stored_tags;
  int64_t* out_stored_digests;
  int64_t* out_actual_digests;
  ViolationSink violation_sink;
  bool has_violation_sink;
  int64_t* verified_counter;
  int64_t* kernel_run_counter;
  int64_t* async_outcomes_row;
};

__global__ __launch_bounds__(kStateDigestBlockSize, 4) void state_canary_verify_single_launch_kernel(
    const StateVerifySingleParams __grid_constant__ p) {
  __shared__ uint64_t s_lanes[kStateDigestBlockSize];
  __shared__ uint64_t s_entry_digests[kStateSingleLaunchMaxEntries];
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b == 0 && threadIdx.x == 0 && p.kernel_run_counter != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(p.kernel_run_counter), 1ULL);
  }
  if (b >= p.num_slots) {
    return;
  }
  const int64_t slot = p.slots[b];
  const int64_t expected_tag_signed = p.expected_prefix_tags[b];
  if (expected_tag_signed == 0 || expected_tag_signed == kStateTagMissingEvidence || slot <= 0 ||
      slot >= p.num_record_slots) {
    if (threadIdx.x == 0) {
      if (expected_tag_signed == 0) {
        if (p.out_fail_bits != nullptr) {
          p.out_fail_bits[b] = 0;
        }
        if (p.out_stored_tags != nullptr) {
          p.out_stored_tags[b] = 0;
          p.out_stored_digests[b] = 0;
          p.out_actual_digests[b] = 0;
        }
        if (p.async_outcomes_row != nullptr && slot != kStateGraphPaddingSlot) {
          atomicAdd(reinterpret_cast<unsigned long long*>(p.async_outcomes_row + 2), 1ULL);
        }
      } else {
        const int64_t fail = (expected_tag_signed == kStateTagMissingEvidence)
                                 ? static_cast<int64_t>(FailReason::kStateMissing)
                                 : static_cast<int64_t>(FailReason::kStateInvalidSlot);
        if (p.out_fail_bits != nullptr) {
          p.out_fail_bits[b] = fail;
        }
        if (p.out_stored_tags != nullptr) {
          p.out_stored_tags[b] = 0;
          p.out_stored_digests[b] = 0;
          p.out_actual_digests[b] = 0;
        }
        if (p.async_outcomes_row != nullptr) {
          atomicAdd(reinterpret_cast<unsigned long long*>(p.async_outcomes_row + 1), 1ULL);
        }
        if (p.has_violation_sink) {
          record_violation(
              p.violation_sink,
              ViolationRow{
                  /* slot_idx = */ slot,
                  /* position = */ 0,
                  /* stored_token = */ 0,
                  /* expected_token = */ expected_tag_signed,
                  /* stored_chain_hash = */ 0,
                  /* expected_aux = */ 0,
                  /* fail_reason_bits = */ fail,
              });
        }
      }
    }
    return;
  }
  const uint64_t expected_tag = static_cast<uint64_t>(expected_tag_signed);
  const uint64_t domain_seed =
      xxh64_avalanche(expected_tag ^ (p.entries.shard_layout_hash * kXxhPrime64_2) ^ kXxhPrime64_3);
  for (int32_t e = 0; e < p.entries.num_entries; ++e) {
    const uint64_t entry_acc = compute_entry_state_digest_block(p.entries, e, slot, domain_seed, s_lanes);
    if (threadIdx.x == 0) {
      s_entry_digests[e] = xxh64_round(0ULL, entry_acc);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const uint64_t actual_digest =
        fold_entry_digests_u64(s_entry_digests, p.entries.num_entries, expected_tag, p.entries.shard_layout_hash);
    const int64_t* src = p.records + slot * kStateCanaryFieldsPerSlot;
    const int64_t stored_tag = src[kStateCanaryFieldPrefixTag];
    const int64_t stored_digest = src[kStateCanaryFieldDigest];
    const int64_t actual_digest_signed = static_cast<int64_t>(actual_digest);
    FailReason fail_bits{};
    if (stored_tag == 0) {
      fail_bits |= FailReason::kStateMissing;
    } else {
      if (stored_tag != expected_tag_signed) {
        fail_bits |= FailReason::kStatePrefixMismatch;
      }
      if (stored_digest != actual_digest_signed) {
        fail_bits |= FailReason::kStateDigestMismatch;
      }
    }
    const int64_t fail_int = static_cast<int64_t>(fail_bits);
    if (p.out_fail_bits != nullptr) {
      p.out_fail_bits[b] = fail_int;
    }
    if (p.out_stored_tags != nullptr) {
      p.out_stored_tags[b] = stored_tag;
      p.out_stored_digests[b] = stored_digest;
      p.out_actual_digests[b] = actual_digest_signed;
    }
    if (p.verified_counter != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(p.verified_counter), 1ULL);
    }
    if (p.async_outcomes_row != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(p.async_outcomes_row + (fail_int != 0 ? 1 : 0)), 1ULL);
    }
    if (fail_int != 0 && p.has_violation_sink) {
      record_violation(
          p.violation_sink,
          ViolationRow{
              /* slot_idx = */ slot,
              /* position = */ 0,
              /* stored_token = */ stored_tag,
              /* expected_token = */ expected_tag_signed,
              /* stored_chain_hash = */ stored_digest,
              /* expected_aux = */ actual_digest_signed,
              /* fail_reason_bits = */ fail_int,
          });
    }
  }
}

SGL_DEVICE int64_t read_idx_any(const void* ptr, bool is_i64, int64_t idx) {
  return is_i64 ? static_cast<const int64_t*>(ptr)[idx] : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
}

struct StatePrepareForwardParams {
  const void* req_pool_indices;
  bool req_is_i64;
  const void* req_to_mamba;
  bool mamba_map_is_i64;
  int64_t num_req_map;
  const void* state_id_v2p;
  bool v2p_is_i64;
  int64_t num_v2p;
  const void* req_to_token;
  bool table_is_i64;
  int64_t table_rows;
  int64_t table_cols;
  int64_t table_stride0;
  const void* seq_lens;
  bool seq_is_i64;
  const void* extend_prefix_lens;
  bool ext_is_i64;
  const void* out_cache_loc;
  bool out_loc_is_i64;
  int64_t out_loc_len;
  LabelRows labels;
  int64_t num_label_slots;
  bool has_labels;
  const int64_t* domain_hashes;
  const int64_t* cpu_pre_tags;
  const int64_t* unverif_mask;
  bool is_extend;
  bool cpu_missing_pre;
  bool need_post_kv_slots;
  uint64_t role_hash;
  int32_t bs;
  int64_t* out_req_indices;
  int64_t* out_phys_slots;
  int64_t* out_pre_tags;
  int64_t* out_post_kv_slots;
  int64_t* out_seq_lens;
  uint8_t* out_active_mask;
};

__global__ void state_canary_prepare_forward_kernel(const StatePrepareForwardParams __grid_constant__ p) {
  const int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (b >= p.bs) {
    return;
  }
  const int64_t req_idx = read_idx_any(p.req_pool_indices, p.req_is_i64, b);
  p.out_req_indices[b] = req_idx;
  const bool unverif = (p.unverif_mask != nullptr && p.unverif_mask[b] != 0);
  const bool active = (req_idx > 0) && !unverif;
  p.out_active_mask[b] = active ? 1 : 0;

  int64_t logical = 0;
  if (req_idx >= 0 && req_idx < p.num_req_map) {
    logical = read_idx_any(p.req_to_mamba, p.mamba_map_is_i64, req_idx);
  }
  int64_t phys = logical;
  if (p.state_id_v2p != nullptr && logical >= 0 && logical < p.num_v2p) {
    phys = read_idx_any(p.state_id_v2p, p.v2p_is_i64, logical);
  }
  p.out_phys_slots[b] = phys;

  const int64_t sl = (p.seq_lens != nullptr) ? read_idx_any(p.seq_lens, p.seq_is_i64, b) : 0;
  p.out_seq_lens[b] = sl;

  int64_t pre_tag = (p.cpu_pre_tags != nullptr) ? p.cpu_pre_tags[b] : 0;
  if (!active) {
    pre_tag = 0;
  } else if (p.cpu_missing_pre && pre_tag == 0) {
    const int64_t pre_len =
        p.is_extend ? ((p.extend_prefix_lens != nullptr) ? read_idx_any(p.extend_prefix_lens, p.ext_is_i64, b) : 0)
                    : (sl > 1 ? sl - 1 : 0);
    if (pre_len > 0) {
      if (p.has_labels && p.domain_hashes != nullptr) {
        const bool in_bounds = (req_idx > 0 && req_idx < p.table_rows && pre_len <= p.table_cols);
        const int64_t kv_slot =
            in_bounds ? read_idx_any(p.req_to_token, p.table_is_i64, req_idx * p.table_stride0 + (pre_len - 1)) : 0;
        if (kv_slot > 0 && kv_slot < p.num_label_slots) {
          const uint64_t chain_hash = compute_slot_hash(p.labels, kv_slot);
          pre_tag = static_cast<int64_t>(compute_state_prefix_tag_u64(
              chain_hash, static_cast<uint64_t>(pre_len), static_cast<uint64_t>(p.domain_hashes[b]), p.role_hash));
        } else {
          pre_tag = kStateTagMissingEvidence;
        }
      } else {
        pre_tag = kStateTagMissingEvidence;
      }
    }
  }
  p.out_pre_tags[b] = pre_tag;

  if (p.need_post_kv_slots) {
    int64_t post_kv = 0;
    if (!p.is_extend && p.out_cache_loc != nullptr && b < p.out_loc_len) {
      post_kv = read_idx_any(p.out_cache_loc, p.out_loc_is_i64, b);
    } else if (active && sl > 0 && req_idx > 0 && req_idx < p.table_rows && sl <= p.table_cols) {
      post_kv = read_idx_any(p.req_to_token, p.table_is_i64, req_idx * p.table_stride0 + (sl - 1));
    }
    p.out_post_kv_slots[b] = post_kv;
  }
}

inline void state_canary_seal_cuda(
    tvm::ffi::TensorView records,
    tvm::ffi::TensorView slots,
    tvm::ffi::TensorView expected_prefix_tags,
    tvm::ffi::TensorView entry_ptrs,
    tvm::ffi::TensorView entry_slot_strides,
    tvm::ffi::TensorView entry_item_bytes,
    tvm::ffi::TensorView entry_meta_hashes,
    int64_t shard_layout_hash,
    tvm::ffi::TensorView entry_digests_scratch,
    const tvm::ffi::Optional<tvm::ffi::TensorView> violation_ring,
    const tvm::ffi::Optional<tvm::ffi::TensorView> violation_write_index,
    const tvm::ffi::Optional<tvm::ffi::TensorView> sealed_counter,
    int64_t kernel_kind,
    bool single_launch) {
  using namespace host;

  SymbolicSize num_record_slots = {"num_record_slots"};
  SymbolicSize num_slots = {"num_slots"};
  SymbolicSize num_entries = {"num_entries"};
  SymbolicSize scratch_len = {"scratch_len"};
  SymbolicDevice device_;
  device_.set_options<kDLGPU>();

  TensorMatcher({num_record_slots, kStateCanaryFieldsPerSlot})
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device_)
      .verify(records);
  TensorMatcher({num_slots})
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device_)
      .verify(slots)
      .verify(expected_prefix_tags);
  TensorMatcher({num_entries})
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device_)
      .verify(entry_ptrs)
      .verify(entry_slot_strides)
      .verify(entry_item_bytes)
      .verify(entry_meta_hashes);
  TensorMatcher({scratch_len}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(entry_digests_scratch);

  int64_t* counter_ptr = nullptr;
  if (sealed_counter.has_value()) {
    TensorMatcher({1}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(sealed_counter.value());
    counter_ptr = static_cast<int64_t*>(sealed_counter.value().data_ptr());
  }

  const int64_t n_slots = num_slots.unwrap();
  const int64_t n_entries = num_entries.unwrap();
  RuntimeCheck(n_entries >= 0, "kv-canary: state num_entries must be non-negative");
  if (n_slots <= 0) {
    return;
  }
  RuntimeCheck(
      scratch_len.unwrap() >= n_slots * n_entries,
      "kv-canary: entry_digests_scratch smaller than num_slots * num_entries");

  uint64_t* scratch_ptr = reinterpret_cast<uint64_t*>(entry_digests_scratch.data_ptr());
  const StateDigestEntries digest_entries{
      /* ptrs = */ static_cast<const int64_t*>(entry_ptrs.data_ptr()),
      /* slot_strides = */ static_cast<const int64_t*>(entry_slot_strides.data_ptr()),
      /* item_bytes = */ static_cast<const int64_t*>(entry_item_bytes.data_ptr()),
      /* meta_hashes = */ static_cast<const int64_t*>(entry_meta_hashes.data_ptr()),
      /* num_entries = */ static_cast<int32_t>(n_entries),
      /* shard_layout_hash = */ static_cast<uint64_t>(shard_layout_hash),
  };

  ViolationSink vsink{};
  bool has_vsink = false;
  if (violation_ring.has_value() && violation_write_index.has_value()) {
    SymbolicSize ring_cap = {"ring_capacity"};
    TensorMatcher({ring_cap, kViolationFields})
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(violation_ring.value());
    TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(violation_write_index.value());
    vsink = ViolationSink{
        /* ring = */ static_cast<int64_t*>(violation_ring.value().data_ptr()),
        /* write_index = */ static_cast<int32_t*>(violation_write_index.value().data_ptr()),
        /* ring_capacity = */ static_cast<int32_t>(ring_cap.unwrap()),
        /* kernel_kind = */ static_cast<int32_t>(kernel_kind),
    };
    has_vsink = true;
  }

  if (single_launch && n_entries > 0 && n_entries <= kStateSingleLaunchMaxEntries) {
    StateSealSingleParams sp{};
    sp.records = static_cast<int64_t*>(records.data_ptr());
    sp.num_record_slots = num_record_slots.unwrap();
    sp.slots = static_cast<const int64_t*>(slots.data_ptr());
    sp.expected_prefix_tags = static_cast<const int64_t*>(expected_prefix_tags.data_ptr());
    sp.num_slots = static_cast<int32_t>(n_slots);
    sp.entries = digest_entries;
    sp.violation_sink = vsink;
    sp.has_violation_sink = has_vsink;
    sp.sealed_counter = counter_ptr;
    LaunchKernel(static_cast<uint32_t>(n_slots), kStateDigestBlockSize, device_.unwrap())(
        state_canary_seal_single_launch_kernel, sp);
    return;
  }

  if (n_entries > 0) {
    StateEntryDigestParams stage1{};
    stage1.num_record_slots = num_record_slots.unwrap();
    stage1.slots = static_cast<const int64_t*>(slots.data_ptr());
    stage1.expected_prefix_tags = static_cast<const int64_t*>(expected_prefix_tags.data_ptr());
    stage1.num_slots = static_cast<int32_t>(n_slots);
    stage1.entries = digest_entries;
    stage1.entry_digests = scratch_ptr;
    LaunchKernel(
        dim3(static_cast<uint32_t>(n_entries), static_cast<uint32_t>(n_slots)),
        kStateDigestBlockSize,
        device_.unwrap())(state_canary_entry_digest_kernel, stage1);
  }

  StateSealParams params{};
  params.records = static_cast<int64_t*>(records.data_ptr());
  params.num_record_slots = num_record_slots.unwrap();
  params.slots = static_cast<const int64_t*>(slots.data_ptr());
  params.expected_prefix_tags = static_cast<const int64_t*>(expected_prefix_tags.data_ptr());
  params.num_slots = static_cast<int32_t>(n_slots);
  params.num_entries = static_cast<int32_t>(n_entries);
  params.shard_layout_hash = static_cast<uint64_t>(shard_layout_hash);
  params.entry_digests = scratch_ptr;
  params.violation_sink = vsink;
  params.has_violation_sink = has_vsink;
  params.sealed_counter = counter_ptr;

  LaunchKernel(static_cast<uint32_t>(n_slots), kStateDigestBlockSize, device_.unwrap())(
      state_canary_seal_finalize_kernel, params);
}

inline void state_canary_seal_fused_cuda(
    tvm::ffi::TensorView records,
    tvm::ffi::TensorView slots,
    tvm::ffi::TensorView expected_prefix_tags,
    tvm::ffi::TensorView entry_ptrs,
    tvm::ffi::TensorView entry_slot_strides,
    tvm::ffi::TensorView entry_item_bytes,
    tvm::ffi::TensorView entry_meta_hashes,
    int64_t shard_layout_hash,
    tvm::ffi::TensorView entry_digests_scratch,
    tvm::ffi::TensorView slot_done,
    const tvm::ffi::Optional<tvm::ffi::TensorView> violation_ring,
    const tvm::ffi::Optional<tvm::ffi::TensorView> violation_write_index,
    const tvm::ffi::Optional<tvm::ffi::TensorView> sealed_counter,
    int64_t kernel_kind) {
  using namespace host;

  SymbolicSize num_record_slots = {"num_record_slots"};
  SymbolicSize num_slots = {"num_slots"};
  SymbolicSize num_entries = {"num_entries"};
  SymbolicSize scratch_len = {"scratch_len"};
  SymbolicDevice device_;
  device_.set_options<kDLGPU>();

  TensorMatcher({num_record_slots, kStateCanaryFieldsPerSlot})
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device_)
      .verify(records);
  TensorMatcher({num_slots})
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device_)
      .verify(slots)
      .verify(expected_prefix_tags);
  TensorMatcher({num_slots}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(slot_done);
  TensorMatcher({num_entries})
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device_)
      .verify(entry_ptrs)
      .verify(entry_slot_strides)
      .verify(entry_item_bytes)
      .verify(entry_meta_hashes);
  TensorMatcher({scratch_len}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(entry_digests_scratch);

  const int64_t n_slots = num_slots.unwrap();
  const int64_t n_entries = num_entries.unwrap();
  RuntimeCheck(n_entries > 0, "kv-canary: fused state seal requires num_entries > 0");
  if (n_slots <= 0) {
    return;
  }
  RuntimeCheck(
      scratch_len.unwrap() >= n_slots * n_entries,
      "kv-canary: entry_digests_scratch smaller than num_slots * num_entries");

  StateSealFusedParams p{};
  p.records = static_cast<int64_t*>(records.data_ptr());
  p.num_record_slots = num_record_slots.unwrap();
  p.slots = static_cast<const int64_t*>(slots.data_ptr());
  p.expected_prefix_tags = static_cast<const int64_t*>(expected_prefix_tags.data_ptr());
  p.num_slots = static_cast<int32_t>(n_slots);
  p.entries = StateDigestEntries{
      /* ptrs = */ static_cast<const int64_t*>(entry_ptrs.data_ptr()),
      /* slot_strides = */ static_cast<const int64_t*>(entry_slot_strides.data_ptr()),
      /* item_bytes = */ static_cast<const int64_t*>(entry_item_bytes.data_ptr()),
      /* meta_hashes = */ static_cast<const int64_t*>(entry_meta_hashes.data_ptr()),
      /* num_entries = */ static_cast<int32_t>(n_entries),
      /* shard_layout_hash = */ static_cast<uint64_t>(shard_layout_hash),
  };
  p.entry_digests = reinterpret_cast<uint64_t*>(entry_digests_scratch.data_ptr());
  p.slot_done = reinterpret_cast<uint32_t*>(slot_done.data_ptr());

  if (violation_ring.has_value() && violation_write_index.has_value()) {
    SymbolicSize ring_cap = {"ring_capacity"};
    TensorMatcher({ring_cap, kViolationFields})
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(violation_ring.value());
    TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(violation_write_index.value());
    p.violation_sink = ViolationSink{
        /* ring = */ static_cast<int64_t*>(violation_ring.value().data_ptr()),
        /* write_index = */ static_cast<int32_t*>(violation_write_index.value().data_ptr()),
        /* ring_capacity = */ static_cast<int32_t>(ring_cap.unwrap()),
        /* kernel_kind = */ static_cast<int32_t>(kernel_kind),
    };
    p.has_violation_sink = true;
  }
  if (sealed_counter.has_value()) {
    TensorMatcher({1}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(sealed_counter.value());
    p.sealed_counter = static_cast<int64_t*>(sealed_counter.value().data_ptr());
  }

  LaunchKernel(
      dim3(static_cast<uint32_t>(n_entries), static_cast<uint32_t>(n_slots)), kStateDigestBlockSize, device_.unwrap())(
      state_canary_seal_fused_kernel, p);
}

inline void state_canary_verify_cuda(
    tvm::ffi::TensorView records,
    tvm::ffi::TensorView slots,
    tvm::ffi::TensorView expected_prefix_tags,
    tvm::ffi::TensorView entry_ptrs,
    tvm::ffi::TensorView entry_slot_strides,
    tvm::ffi::TensorView entry_item_bytes,
    tvm::ffi::TensorView entry_meta_hashes,
    int64_t shard_layout_hash,
    tvm::ffi::TensorView entry_digests_scratch,
    const tvm::ffi::Optional<tvm::ffi::TensorView> out_fail_bits,
    const tvm::ffi::Optional<tvm::ffi::TensorView> out_stored_tags,
    const tvm::ffi::Optional<tvm::ffi::TensorView> out_stored_digests,
    const tvm::ffi::Optional<tvm::ffi::TensorView> out_actual_digests,
    const tvm::ffi::Optional<tvm::ffi::TensorView> violation_ring,
    const tvm::ffi::Optional<tvm::ffi::TensorView> violation_write_index,
    const tvm::ffi::Optional<tvm::ffi::TensorView> verified_counter,
    const tvm::ffi::Optional<tvm::ffi::TensorView> kernel_run_counter,
    const tvm::ffi::Optional<tvm::ffi::TensorView> async_outcomes_row,
    int64_t kernel_kind,
    bool single_launch) {
  using namespace host;

  SymbolicSize num_record_slots = {"num_record_slots"};
  SymbolicSize num_slots = {"num_slots"};
  SymbolicSize num_entries = {"num_entries"};
  SymbolicSize scratch_len = {"scratch_len"};
  SymbolicDevice device_;
  device_.set_options<kDLGPU>();

  TensorMatcher({num_record_slots, kStateCanaryFieldsPerSlot})
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device_)
      .verify(records);
  TensorMatcher({num_slots})
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device_)
      .verify(slots)
      .verify(expected_prefix_tags);
  const bool has_fail_bits = out_fail_bits.has_value();
  const bool has_any_diag =
      out_stored_tags.has_value() || out_stored_digests.has_value() || out_actual_digests.has_value();
  if (has_any_diag) {
    RuntimeCheck(
        has_fail_bits && out_stored_tags.has_value() && out_stored_digests.has_value() &&
            out_actual_digests.has_value(),
        "kv-canary: detailed state verify outputs must be provided as a complete set");
    TensorMatcher({num_slots})
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(out_fail_bits.value())
        .verify(out_stored_tags.value())
        .verify(out_stored_digests.value())
        .verify(out_actual_digests.value());
  } else if (has_fail_bits) {
    TensorMatcher({num_slots}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(out_fail_bits.value());
  }
  const bool has_ring = violation_ring.has_value() && violation_write_index.has_value();
  const bool has_async_outcomes = async_outcomes_row.has_value();
  RuntimeCheck(
      has_fail_bits || has_ring || has_async_outcomes,
      "kv-canary: state verify requires out_fail_bits, violation_ring, or async_outcomes_row sink");
  TensorMatcher({num_entries})
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device_)
      .verify(entry_ptrs)
      .verify(entry_slot_strides)
      .verify(entry_item_bytes)
      .verify(entry_meta_hashes);
  TensorMatcher({scratch_len}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(entry_digests_scratch);

  const int64_t n_slots = num_slots.unwrap();
  const int64_t n_entries = num_entries.unwrap();
  RuntimeCheck(n_entries >= 0, "kv-canary: state num_entries must be non-negative");
  if (n_slots <= 0) {
    return;
  }
  RuntimeCheck(
      scratch_len.unwrap() >= n_slots * n_entries,
      "kv-canary: entry_digests_scratch smaller than num_slots * num_entries");

  uint64_t* scratch_ptr = reinterpret_cast<uint64_t*>(entry_digests_scratch.data_ptr());
  const StateDigestEntries digest_entries{
      /* ptrs = */ static_cast<const int64_t*>(entry_ptrs.data_ptr()),
      /* slot_strides = */ static_cast<const int64_t*>(entry_slot_strides.data_ptr()),
      /* item_bytes = */ static_cast<const int64_t*>(entry_item_bytes.data_ptr()),
      /* meta_hashes = */ static_cast<const int64_t*>(entry_meta_hashes.data_ptr()),
      /* num_entries = */ static_cast<int32_t>(n_entries),
      /* shard_layout_hash = */ static_cast<uint64_t>(shard_layout_hash),
  };

  ViolationSink vsink{};
  if (has_ring) {
    SymbolicSize ring_cap = {"ring_capacity"};
    TensorMatcher({ring_cap, kViolationFields})
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(violation_ring.value());
    TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(violation_write_index.value());
    vsink = ViolationSink{
        /* ring = */ static_cast<int64_t*>(violation_ring.value().data_ptr()),
        /* write_index = */ static_cast<int32_t*>(violation_write_index.value().data_ptr()),
        /* ring_capacity = */ static_cast<int32_t>(ring_cap.unwrap()),
        /* kernel_kind = */ static_cast<int32_t>(kernel_kind),
    };
  }
  int64_t* verified_ptr = nullptr;
  if (verified_counter.has_value()) {
    TensorMatcher({1}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(verified_counter.value());
    verified_ptr = static_cast<int64_t*>(verified_counter.value().data_ptr());
  }
  int64_t* krun_ptr = nullptr;
  if (kernel_run_counter.has_value()) {
    TensorMatcher({1}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(kernel_run_counter.value());
    krun_ptr = static_cast<int64_t*>(kernel_run_counter.value().data_ptr());
  }
  int64_t* aout_ptr = nullptr;
  if (has_async_outcomes) {
    TensorMatcher({3}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(async_outcomes_row.value());
    aout_ptr = static_cast<int64_t*>(async_outcomes_row.value().data_ptr());
  }

  if (single_launch && n_entries > 0 && n_entries <= kStateSingleLaunchMaxEntries) {
    StateVerifySingleParams vp{};
    vp.records = static_cast<const int64_t*>(records.data_ptr());
    vp.num_record_slots = num_record_slots.unwrap();
    vp.slots = static_cast<const int64_t*>(slots.data_ptr());
    vp.expected_prefix_tags = static_cast<const int64_t*>(expected_prefix_tags.data_ptr());
    vp.num_slots = static_cast<int32_t>(n_slots);
    vp.entries = digest_entries;
    vp.out_fail_bits = has_fail_bits ? static_cast<int64_t*>(out_fail_bits.value().data_ptr()) : nullptr;
    vp.out_stored_tags = has_any_diag ? static_cast<int64_t*>(out_stored_tags.value().data_ptr()) : nullptr;
    vp.out_stored_digests = has_any_diag ? static_cast<int64_t*>(out_stored_digests.value().data_ptr()) : nullptr;
    vp.out_actual_digests = has_any_diag ? static_cast<int64_t*>(out_actual_digests.value().data_ptr()) : nullptr;
    vp.violation_sink = vsink;
    vp.has_violation_sink = has_ring;
    vp.verified_counter = verified_ptr;
    vp.kernel_run_counter = krun_ptr;
    vp.async_outcomes_row = aout_ptr;
    LaunchKernel(static_cast<uint32_t>(n_slots), kStateDigestBlockSize, device_.unwrap())(
        state_canary_verify_single_launch_kernel, vp);
    return;
  }

  if (n_entries > 0) {
    StateEntryDigestParams stage1{};
    stage1.num_record_slots = num_record_slots.unwrap();
    stage1.slots = static_cast<const int64_t*>(slots.data_ptr());
    stage1.expected_prefix_tags = static_cast<const int64_t*>(expected_prefix_tags.data_ptr());
    stage1.num_slots = static_cast<int32_t>(n_slots);
    stage1.entries = digest_entries;
    stage1.entry_digests = scratch_ptr;
    LaunchKernel(
        dim3(static_cast<uint32_t>(n_entries), static_cast<uint32_t>(n_slots)),
        kStateDigestBlockSize,
        device_.unwrap())(state_canary_entry_digest_kernel, stage1);
  }

  StateVerifyParams params{};
  params.records = static_cast<const int64_t*>(records.data_ptr());
  params.num_record_slots = num_record_slots.unwrap();
  params.slots = static_cast<const int64_t*>(slots.data_ptr());
  params.expected_prefix_tags = static_cast<const int64_t*>(expected_prefix_tags.data_ptr());
  params.num_slots = static_cast<int32_t>(n_slots);
  params.num_entries = static_cast<int32_t>(n_entries);
  params.shard_layout_hash = static_cast<uint64_t>(shard_layout_hash);
  params.entry_digests = scratch_ptr;
  params.out_fail_bits = has_fail_bits ? static_cast<int64_t*>(out_fail_bits.value().data_ptr()) : nullptr;
  params.out_stored_tags = has_any_diag ? static_cast<int64_t*>(out_stored_tags.value().data_ptr()) : nullptr;
  params.out_stored_digests = has_any_diag ? static_cast<int64_t*>(out_stored_digests.value().data_ptr()) : nullptr;
  params.out_actual_digests = has_any_diag ? static_cast<int64_t*>(out_actual_digests.value().data_ptr()) : nullptr;
  params.violation_sink = vsink;
  params.has_violation_sink = has_ring;
  params.verified_counter = verified_ptr;
  params.kernel_run_counter = krun_ptr;
  params.async_outcomes_row = aout_ptr;

  LaunchKernel(static_cast<uint32_t>(n_slots), kStateDigestBlockSize, device_.unwrap())(
      state_canary_verify_finalize_kernel, params);
}

inline void state_canary_verify_fused_cuda(
    tvm::ffi::TensorView records,
    tvm::ffi::TensorView slots,
    tvm::ffi::TensorView expected_prefix_tags,
    tvm::ffi::TensorView entry_ptrs,
    tvm::ffi::TensorView entry_slot_strides,
    tvm::ffi::TensorView entry_item_bytes,
    tvm::ffi::TensorView entry_meta_hashes,
    int64_t shard_layout_hash,
    tvm::ffi::TensorView entry_digests_scratch,
    tvm::ffi::TensorView slot_done,
    const tvm::ffi::Optional<tvm::ffi::TensorView> out_fail_bits,
    const tvm::ffi::Optional<tvm::ffi::TensorView> out_stored_tags,
    const tvm::ffi::Optional<tvm::ffi::TensorView> out_stored_digests,
    const tvm::ffi::Optional<tvm::ffi::TensorView> out_actual_digests,
    const tvm::ffi::Optional<tvm::ffi::TensorView> violation_ring,
    const tvm::ffi::Optional<tvm::ffi::TensorView> violation_write_index,
    const tvm::ffi::Optional<tvm::ffi::TensorView> verified_counter,
    const tvm::ffi::Optional<tvm::ffi::TensorView> kernel_run_counter,
    const tvm::ffi::Optional<tvm::ffi::TensorView> async_outcomes_row,
    int64_t kernel_kind) {
  using namespace host;

  SymbolicSize num_record_slots = {"num_record_slots"};
  SymbolicSize num_slots = {"num_slots"};
  SymbolicSize num_entries = {"num_entries"};
  SymbolicSize scratch_len = {"scratch_len"};
  SymbolicDevice device_;
  device_.set_options<kDLGPU>();

  TensorMatcher({num_record_slots, kStateCanaryFieldsPerSlot})
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device_)
      .verify(records);
  TensorMatcher({num_slots})
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device_)
      .verify(slots)
      .verify(expected_prefix_tags);
  TensorMatcher({num_slots}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(slot_done);
  TensorMatcher({num_entries})
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device_)
      .verify(entry_ptrs)
      .verify(entry_slot_strides)
      .verify(entry_item_bytes)
      .verify(entry_meta_hashes);
  TensorMatcher({scratch_len}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(entry_digests_scratch);

  const int64_t n_slots = num_slots.unwrap();
  const int64_t n_entries = num_entries.unwrap();
  RuntimeCheck(n_entries > 0, "kv-canary: fused state verify requires num_entries > 0");
  if (n_slots <= 0) {
    return;
  }
  RuntimeCheck(
      scratch_len.unwrap() >= n_slots * n_entries,
      "kv-canary: entry_digests_scratch smaller than num_slots * num_entries");

  const bool has_fail_bits = out_fail_bits.has_value();
  const bool has_any_diag =
      out_stored_tags.has_value() || out_stored_digests.has_value() || out_actual_digests.has_value();
  if (has_any_diag) {
    RuntimeCheck(
        has_fail_bits && out_stored_tags.has_value() && out_stored_digests.has_value() &&
            out_actual_digests.has_value(),
        "kv-canary: detailed state verify outputs must be provided as a complete set");
    TensorMatcher({num_slots})
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(out_fail_bits.value())
        .verify(out_stored_tags.value())
        .verify(out_stored_digests.value())
        .verify(out_actual_digests.value());
  } else if (has_fail_bits) {
    TensorMatcher({num_slots}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(out_fail_bits.value());
  }

  StateVerifyFusedParams p{};
  p.records = static_cast<const int64_t*>(records.data_ptr());
  p.num_record_slots = num_record_slots.unwrap();
  p.slots = static_cast<const int64_t*>(slots.data_ptr());
  p.expected_prefix_tags = static_cast<const int64_t*>(expected_prefix_tags.data_ptr());
  p.num_slots = static_cast<int32_t>(n_slots);
  p.entries = StateDigestEntries{
      /* ptrs = */ static_cast<const int64_t*>(entry_ptrs.data_ptr()),
      /* slot_strides = */ static_cast<const int64_t*>(entry_slot_strides.data_ptr()),
      /* item_bytes = */ static_cast<const int64_t*>(entry_item_bytes.data_ptr()),
      /* meta_hashes = */ static_cast<const int64_t*>(entry_meta_hashes.data_ptr()),
      /* num_entries = */ static_cast<int32_t>(n_entries),
      /* shard_layout_hash = */ static_cast<uint64_t>(shard_layout_hash),
  };
  p.entry_digests = reinterpret_cast<uint64_t*>(entry_digests_scratch.data_ptr());
  p.slot_done = reinterpret_cast<uint32_t*>(slot_done.data_ptr());
  p.out_fail_bits = has_fail_bits ? static_cast<int64_t*>(out_fail_bits.value().data_ptr()) : nullptr;
  p.out_stored_tags = has_any_diag ? static_cast<int64_t*>(out_stored_tags.value().data_ptr()) : nullptr;
  p.out_stored_digests = has_any_diag ? static_cast<int64_t*>(out_stored_digests.value().data_ptr()) : nullptr;
  p.out_actual_digests = has_any_diag ? static_cast<int64_t*>(out_actual_digests.value().data_ptr()) : nullptr;

  if (violation_ring.has_value() && violation_write_index.has_value()) {
    SymbolicSize ring_cap = {"ring_capacity"};
    TensorMatcher({ring_cap, kViolationFields})
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(violation_ring.value());
    TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(violation_write_index.value());
    p.violation_sink = ViolationSink{
        /* ring = */ static_cast<int64_t*>(violation_ring.value().data_ptr()),
        /* write_index = */ static_cast<int32_t*>(violation_write_index.value().data_ptr()),
        /* ring_capacity = */ static_cast<int32_t>(ring_cap.unwrap()),
        /* kernel_kind = */ static_cast<int32_t>(kernel_kind),
    };
    p.has_violation_sink = true;
  }
  if (verified_counter.has_value()) {
    TensorMatcher({1}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(verified_counter.value());
    p.verified_counter = static_cast<int64_t*>(verified_counter.value().data_ptr());
  }
  if (kernel_run_counter.has_value()) {
    TensorMatcher({1}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(kernel_run_counter.value());
    p.kernel_run_counter = static_cast<int64_t*>(kernel_run_counter.value().data_ptr());
  }
  if (async_outcomes_row.has_value()) {
    TensorMatcher({3}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(async_outcomes_row.value());
    p.async_outcomes_row = static_cast<int64_t*>(async_outcomes_row.value().data_ptr());
  }

  LaunchKernel(
      dim3(static_cast<uint32_t>(n_entries), static_cast<uint32_t>(n_slots)), kStateDigestBlockSize, device_.unwrap())(
      state_canary_verify_fused_kernel, p);
}

inline void state_canary_derive_tags_from_labels_cuda(
    tvm::ffi::TensorView canary_buf,
    tvm::ffi::TensorView kv_slots,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView domain_hashes,
    const tvm::ffi::Optional<tvm::ffi::TensorView> active_mask,
    const tvm::ffi::Optional<tvm::ffi::TensorView> enable_flag,
    int64_t role_hash,
    tvm::ffi::TensorView out_tags) {
  using namespace host;

  SymbolicSize num_lanes = {"num_lanes"};
  SymbolicDevice device_;
  device_.set_options<kDLGPU>();

  const LabelRows labels = match_label_rows(canary_buf, device_);
  const int64_t num_label_slots = canary_buf.size(0) * canary_buf.size(1);
  TensorMatcher({num_lanes})
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device_)
      .verify(kv_slots)
      .verify(seq_lens)
      .verify(domain_hashes)
      .verify(out_tags);

  const uint8_t* mask_ptr = nullptr;
  if (active_mask.has_value()) {
    TensorMatcher({num_lanes}).with_dtype<uint8_t>().with_device<kDLGPU>(device_).verify(active_mask.value());
    mask_ptr = static_cast<const uint8_t*>(active_mask.value().data_ptr());
  }
  const int32_t* enable_ptr = nullptr;
  if (enable_flag.has_value()) {
    TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(enable_flag.value());
    enable_ptr = static_cast<const int32_t*>(enable_flag.value().data_ptr());
  }

  const int64_t n = num_lanes.unwrap();
  if (n <= 0) {
    return;
  }

  DeriveTagsFromLabelsParams params{};
  params.labels = labels;
  params.num_label_slots = num_label_slots;
  params.kv_slots = static_cast<const int64_t*>(kv_slots.data_ptr());
  params.seq_lens = static_cast<const int64_t*>(seq_lens.data_ptr());
  params.domain_hashes = static_cast<const int64_t*>(domain_hashes.data_ptr());
  params.active_mask = mask_ptr;
  params.enable_flag = enable_ptr;
  params.role_hash = static_cast<uint64_t>(role_hash);
  params.out_tags = static_cast<int64_t*>(out_tags.data_ptr());
  params.num_lanes = static_cast<int32_t>(n);

  constexpr uint32_t kThreads = 128;
  const uint32_t blocks = static_cast<uint32_t>((n + kThreads - 1) / kThreads);
  LaunchKernel(blocks, kThreads, device_.unwrap())(state_canary_derive_tags_from_labels_kernel, params);
}

inline bool _check_int_32_or_64(const tvm::ffi::TensorView& tv, const char* name) {
  const DLDataType dt = tv.dtype();
  CHECK_HOST(dt.code == kDLInt && (dt.bits == 32 || dt.bits == 64) && dt.lanes == 1)
      << "kv-canary: " << name << " must be int32 or int64";
  return dt.bits == 64;
}

inline void state_canary_prepare_forward_cuda(
    tvm::ffi::TensorView req_pool_indices,
    tvm::ffi::TensorView req_to_mamba,
    const tvm::ffi::Optional<tvm::ffi::TensorView> state_id_v2p,
    tvm::ffi::TensorView req_to_token,
    const tvm::ffi::Optional<tvm::ffi::TensorView> seq_lens,
    const tvm::ffi::Optional<tvm::ffi::TensorView> extend_prefix_lens,
    const tvm::ffi::Optional<tvm::ffi::TensorView> out_cache_loc,
    const tvm::ffi::Optional<tvm::ffi::TensorView> canary_buf,
    const tvm::ffi::Optional<tvm::ffi::TensorView> domain_hashes,
    const tvm::ffi::Optional<tvm::ffi::TensorView> cpu_pre_tags,
    const tvm::ffi::Optional<tvm::ffi::TensorView> unverif_mask,
    bool is_extend,
    bool cpu_missing_pre,
    bool need_post_kv_slots,
    int64_t role_hash,
    tvm::ffi::TensorView out_req_indices,
    tvm::ffi::TensorView out_phys_slots,
    tvm::ffi::TensorView out_pre_tags,
    tvm::ffi::TensorView out_post_kv_slots,
    tvm::ffi::TensorView out_seq_lens,
    tvm::ffi::TensorView out_active_mask) {
  using namespace host;

  SymbolicSize bs = {"bs"};
  SymbolicDevice device_;
  device_.set_options<kDLGPU>();

  TensorMatcher({bs}).with_dtype<int32_t, int64_t>().with_device<kDLGPU>(device_).verify(req_pool_indices);
  TensorMatcher({-1}).with_dtype<int32_t, int64_t>().with_device<kDLGPU>(device_).verify(req_to_mamba);
  TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<int32_t, int64_t>().with_device<kDLGPU>(device_).verify(
      req_to_token);
  TensorMatcher({bs})
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device_)
      .verify(out_req_indices)
      .verify(out_phys_slots)
      .verify(out_pre_tags)
      .verify(out_post_kv_slots)
      .verify(out_seq_lens);
  TensorMatcher({bs}).with_dtype<uint8_t>().with_device<kDLGPU>(device_).verify(out_active_mask);

  const int64_t n = bs.unwrap();
  if (n <= 0) {
    return;
  }

  StatePrepareForwardParams p{};
  p.req_pool_indices = req_pool_indices.data_ptr();
  p.req_is_i64 = _check_int_32_or_64(req_pool_indices, "req_pool_indices");
  p.req_to_mamba = req_to_mamba.data_ptr();
  p.mamba_map_is_i64 = _check_int_32_or_64(req_to_mamba, "req_to_mamba");
  p.num_req_map = req_to_mamba.size(0);
  if (state_id_v2p.has_value()) {
    TensorMatcher({-1}).with_dtype<int32_t, int64_t>().with_device<kDLGPU>(device_).verify(state_id_v2p.value());
    p.state_id_v2p = state_id_v2p.value().data_ptr();
    p.v2p_is_i64 = _check_int_32_or_64(state_id_v2p.value(), "state_id_v2p");
    p.num_v2p = state_id_v2p.value().size(0);
  }
  p.req_to_token = req_to_token.data_ptr();
  p.table_is_i64 = _check_int_32_or_64(req_to_token, "req_to_token");
  p.table_rows = req_to_token.size(0);
  p.table_cols = req_to_token.size(1);
  p.table_stride0 = req_to_token.stride(0);

  if (seq_lens.has_value()) {
    TensorMatcher({bs}).with_dtype<int32_t, int64_t>().with_device<kDLGPU>(device_).verify(seq_lens.value());
    p.seq_lens = seq_lens.value().data_ptr();
    p.seq_is_i64 = _check_int_32_or_64(seq_lens.value(), "seq_lens");
  }
  if (extend_prefix_lens.has_value()) {
    TensorMatcher({bs}).with_dtype<int32_t, int64_t>().with_device<kDLGPU>(device_).verify(extend_prefix_lens.value());
    p.extend_prefix_lens = extend_prefix_lens.value().data_ptr();
    p.ext_is_i64 = _check_int_32_or_64(extend_prefix_lens.value(), "extend_prefix_lens");
  }
  if (out_cache_loc.has_value()) {
    TensorMatcher({-1}).with_dtype<int32_t, int64_t>().with_device<kDLGPU>(device_).verify(out_cache_loc.value());
    p.out_cache_loc = out_cache_loc.value().data_ptr();
    p.out_loc_is_i64 = _check_int_32_or_64(out_cache_loc.value(), "out_cache_loc");
    p.out_loc_len = out_cache_loc.value().size(0);
  }
  if (canary_buf.has_value()) {
    p.labels = match_label_rows(canary_buf.value(), device_);
    p.num_label_slots = canary_buf.value().size(0) * canary_buf.value().size(1);
    p.has_labels = true;
  }
  if (domain_hashes.has_value()) {
    TensorMatcher({bs}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(domain_hashes.value());
    p.domain_hashes = static_cast<const int64_t*>(domain_hashes.value().data_ptr());
  }
  if (cpu_pre_tags.has_value()) {
    TensorMatcher({bs}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(cpu_pre_tags.value());
    p.cpu_pre_tags = static_cast<const int64_t*>(cpu_pre_tags.value().data_ptr());
  }
  if (unverif_mask.has_value()) {
    TensorMatcher({bs}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(unverif_mask.value());
    p.unverif_mask = static_cast<const int64_t*>(unverif_mask.value().data_ptr());
  }
  p.is_extend = is_extend;
  p.cpu_missing_pre = cpu_missing_pre;
  p.need_post_kv_slots = need_post_kv_slots;
  p.role_hash = static_cast<uint64_t>(role_hash);
  p.bs = static_cast<int32_t>(n);
  p.out_req_indices = static_cast<int64_t*>(out_req_indices.data_ptr());
  p.out_phys_slots = static_cast<int64_t*>(out_phys_slots.data_ptr());
  p.out_pre_tags = static_cast<int64_t*>(out_pre_tags.data_ptr());
  p.out_post_kv_slots = static_cast<int64_t*>(out_post_kv_slots.data_ptr());
  p.out_seq_lens = static_cast<int64_t*>(out_seq_lens.data_ptr());
  p.out_active_mask = static_cast<uint8_t*>(out_active_mask.data_ptr());

  constexpr uint32_t kThreads = 128;
  const uint32_t blocks = static_cast<uint32_t>((n + kThreads - 1) / kThreads);
  LaunchKernel(blocks, kThreads, device_.unwrap())(state_canary_prepare_forward_kernel, p);
}

struct StatePrepareGraphDecodeParams {
  const void* req_pool_indices;
  bool req_is_i64;
  const void* req_to_mamba;
  bool mamba_map_is_i64;
  int64_t num_req_map;
  const void* state_id_v2p;
  bool v2p_is_i64;
  int64_t num_v2p;
  const void* req_to_token;
  bool table_is_i64;
  int64_t table_rows;
  int64_t table_cols;
  int64_t table_stride0;
  const void* seq_lens;
  bool seq_is_i64;
  const void* out_cache_loc;
  bool out_loc_is_i64;
  int64_t out_loc_len;
  const void* input_ids;
  bool ids_is_i64;
  int64_t ids_len;
  const void* positions;
  bool pos_is_i64;
  int64_t pos_len;
  LabelRows labels;
  int64_t num_label_slots;
  const int64_t* req_domain_table;
  const uint8_t* req_unverif_table;
  int64_t num_req_domains;
  const int32_t* enable_flag;
  uint64_t role_hash;
  int32_t bs;
  int64_t* out_req_indices;
  int64_t* out_phys_slots;
  int64_t* out_pre_tags;
  int64_t* out_post_tags;
  int64_t* out_post_kv_slots;
  int64_t* out_seq_lens;
  int64_t* out_domain_hashes;
  uint8_t* out_active_mask;
};

// Graph-capturable 1-CTA decode state-canary preparation kernel.
// Runs ahead of the in-graph shared_read_done marker so post-forward sealing
// reads only runner-owned buffers. Precomputes BOTH pre-tags and post-tags
// (eliminating a separate derive_tags launch and keeping seal_fused lean).
__global__ void state_canary_prepare_graph_decode_kernel(const StatePrepareGraphDecodeParams __grid_constant__ p) {
  const int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (b >= p.bs) {
    return;
  }
  const int64_t req_idx = read_idx_any(p.req_pool_indices, p.req_is_i64, b);
  if (req_idx == 0 || (p.enable_flag != nullptr && p.enable_flag[0] == 0)) {
    p.out_req_indices[b] = 0;
    p.out_phys_slots[b] = kStateGraphPaddingSlot;
    p.out_pre_tags[b] = 0;
    p.out_post_tags[b] = 0;
    p.out_post_kv_slots[b] = 0;
    p.out_seq_lens[b] = 0;
    p.out_domain_hashes[b] = 0;
    p.out_active_mask[b] = 0;
    return;
  }
  p.out_req_indices[b] = req_idx;
  const bool in_dom = (req_idx > 0 && req_idx < p.num_req_domains);
  const bool unverif = in_dom && (p.req_unverif_table[req_idx] != 0);
  const bool active = in_dom && !unverif;
  p.out_active_mask[b] = active ? 1 : 0;

  const int64_t dom_hash = in_dom ? p.req_domain_table[req_idx] : 0;
  p.out_domain_hashes[b] = dom_hash;

  int64_t logical = 0;
  if (req_idx >= 0 && req_idx < p.num_req_map) {
    logical = read_idx_any(p.req_to_mamba, p.mamba_map_is_i64, req_idx);
  }
  int64_t phys = logical;
  if (p.state_id_v2p != nullptr && logical >= 0 && logical < p.num_v2p) {
    phys = read_idx_any(p.state_id_v2p, p.v2p_is_i64, logical);
  }
  p.out_phys_slots[b] = phys;

  const int64_t sl = read_idx_any(p.seq_lens, p.seq_is_i64, b);
  p.out_seq_lens[b] = sl;

  int64_t pre_tag = 0;
  uint64_t pre_chain_hash = splitmix64(kCanaryChainAnchor);
  bool pre_ok = true;
  if (active && sl > 1) {
    const int64_t pre_len = sl - 1;
    const bool in_bounds = (req_idx > 0 && req_idx < p.table_rows && pre_len <= p.table_cols);
    const int64_t kv_slot =
        in_bounds ? read_idx_any(p.req_to_token, p.table_is_i64, req_idx * p.table_stride0 + (pre_len - 1)) : 0;
    if (kv_slot > 0 && kv_slot < p.num_label_slots) {
      pre_chain_hash = compute_slot_hash(p.labels, kv_slot);
      pre_tag = static_cast<int64_t>(compute_state_prefix_tag_u64(
          pre_chain_hash, static_cast<uint64_t>(pre_len), static_cast<uint64_t>(dom_hash), p.role_hash));
    } else {
      pre_tag = kStateTagMissingEvidence;
      pre_ok = false;
    }
  }
  p.out_pre_tags[b] = pre_tag;

  int64_t post_kv = 0;
  if (active && b < p.out_loc_len) {
    post_kv = read_idx_any(p.out_cache_loc, p.out_loc_is_i64, b);
  }
  p.out_post_kv_slots[b] = post_kv;

  int64_t post_tag = 0;
  if (active && sl > 0) {
    if (!pre_ok || post_kv <= 0 || post_kv >= p.num_label_slots || b >= p.ids_len || b >= p.pos_len) {
      post_tag = kStateTagMissingEvidence;
    } else {
      const uint64_t tok = static_cast<uint64_t>(read_idx_any(p.input_ids, p.ids_is_i64, b));
      const uint64_t pos = static_cast<uint64_t>(read_idx_any(p.positions, p.pos_is_i64, b));
      const uint64_t post_chain = splitmix64_mix3(pre_chain_hash, tok, pos);
      post_tag = static_cast<int64_t>(compute_state_prefix_tag_u64(
          post_chain, static_cast<uint64_t>(sl), static_cast<uint64_t>(dom_hash), p.role_hash));
    }
  }
  p.out_post_tags[b] = post_tag;
}

inline void state_canary_prepare_graph_decode_cuda(
    tvm::ffi::TensorView req_pool_indices,
    tvm::ffi::TensorView req_to_mamba,
    const tvm::ffi::Optional<tvm::ffi::TensorView> state_id_v2p,
    tvm::ffi::TensorView req_to_token,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView out_cache_loc,
    tvm::ffi::TensorView input_ids,
    tvm::ffi::TensorView positions,
    tvm::ffi::TensorView canary_buf,
    tvm::ffi::TensorView req_domain_table,
    tvm::ffi::TensorView req_unverif_table,
    tvm::ffi::TensorView enable_flag,
    int64_t role_hash,
    tvm::ffi::TensorView out_req_indices,
    tvm::ffi::TensorView out_phys_slots,
    tvm::ffi::TensorView out_pre_tags,
    tvm::ffi::TensorView out_post_tags,
    tvm::ffi::TensorView out_post_kv_slots,
    tvm::ffi::TensorView out_seq_lens,
    tvm::ffi::TensorView out_domain_hashes,
    tvm::ffi::TensorView out_active_mask) {
  using namespace host;

  SymbolicSize bs = {"bs"};
  SymbolicSize num_doms = {"num_req_domains"};
  SymbolicDevice device_;
  device_.set_options<kDLGPU>();

  TensorMatcher({bs})
      .with_dtype<int32_t, int64_t>()
      .with_device<kDLGPU>(device_)
      .verify(req_pool_indices)
      .verify(seq_lens);
  TensorMatcher({-1}).with_dtype<int32_t, int64_t>().with_device<kDLGPU>(device_).verify(req_to_mamba);
  TensorMatcher({-1}).with_dtype<int32_t, int64_t>().with_device<kDLGPU>(device_).verify(out_cache_loc);
  TensorMatcher({-1}).with_dtype<int32_t, int64_t>().with_device<kDLGPU>(device_).verify(input_ids);
  TensorMatcher({-1}).with_dtype<int32_t, int64_t>().with_device<kDLGPU>(device_).verify(positions);
  TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<int32_t, int64_t>().with_device<kDLGPU>(device_).verify(
      req_to_token);
  TensorMatcher({num_doms}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(req_domain_table);
  TensorMatcher({num_doms}).with_dtype<uint8_t>().with_device<kDLGPU>(device_).verify(req_unverif_table);
  TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(enable_flag);
  TensorMatcher({bs})
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device_)
      .verify(out_req_indices)
      .verify(out_phys_slots)
      .verify(out_pre_tags)
      .verify(out_post_tags)
      .verify(out_post_kv_slots)
      .verify(out_seq_lens)
      .verify(out_domain_hashes);
  TensorMatcher({bs}).with_dtype<uint8_t>().with_device<kDLGPU>(device_).verify(out_active_mask);

  const int64_t n = bs.unwrap();
  if (n <= 0) {
    return;
  }

  StatePrepareGraphDecodeParams p{};
  p.req_pool_indices = req_pool_indices.data_ptr();
  p.req_is_i64 = _check_int_32_or_64(req_pool_indices, "req_pool_indices");
  p.req_to_mamba = req_to_mamba.data_ptr();
  p.mamba_map_is_i64 = _check_int_32_or_64(req_to_mamba, "req_to_mamba");
  p.num_req_map = req_to_mamba.size(0);
  if (state_id_v2p.has_value()) {
    TensorMatcher({-1}).with_dtype<int32_t, int64_t>().with_device<kDLGPU>(device_).verify(state_id_v2p.value());
    p.state_id_v2p = state_id_v2p.value().data_ptr();
    p.v2p_is_i64 = _check_int_32_or_64(state_id_v2p.value(), "state_id_v2p");
    p.num_v2p = state_id_v2p.value().size(0);
  }
  p.req_to_token = req_to_token.data_ptr();
  p.table_is_i64 = _check_int_32_or_64(req_to_token, "req_to_token");
  p.table_rows = req_to_token.size(0);
  p.table_cols = req_to_token.size(1);
  p.table_stride0 = req_to_token.stride(0);
  p.seq_lens = seq_lens.data_ptr();
  p.seq_is_i64 = _check_int_32_or_64(seq_lens, "seq_lens");
  p.out_cache_loc = out_cache_loc.data_ptr();
  p.out_loc_is_i64 = _check_int_32_or_64(out_cache_loc, "out_cache_loc");
  p.out_loc_len = out_cache_loc.size(0);
  p.input_ids = input_ids.data_ptr();
  p.ids_is_i64 = _check_int_32_or_64(input_ids, "input_ids");
  p.ids_len = input_ids.size(0);
  p.positions = positions.data_ptr();
  p.pos_is_i64 = _check_int_32_or_64(positions, "positions");
  p.pos_len = positions.size(0);
  p.labels = match_label_rows(canary_buf, device_);
  p.num_label_slots = canary_buf.size(0) * canary_buf.size(1);
  p.req_domain_table = static_cast<const int64_t*>(req_domain_table.data_ptr());
  p.req_unverif_table = static_cast<const uint8_t*>(req_unverif_table.data_ptr());
  p.num_req_domains = num_doms.unwrap();
  p.enable_flag = static_cast<const int32_t*>(enable_flag.data_ptr());
  p.role_hash = static_cast<uint64_t>(role_hash);
  p.bs = static_cast<int32_t>(n);
  p.out_req_indices = static_cast<int64_t*>(out_req_indices.data_ptr());
  p.out_phys_slots = static_cast<int64_t*>(out_phys_slots.data_ptr());
  p.out_pre_tags = static_cast<int64_t*>(out_pre_tags.data_ptr());
  p.out_post_tags = static_cast<int64_t*>(out_post_tags.data_ptr());
  p.out_post_kv_slots = static_cast<int64_t*>(out_post_kv_slots.data_ptr());
  p.out_seq_lens = static_cast<int64_t*>(out_seq_lens.data_ptr());
  p.out_domain_hashes = static_cast<int64_t*>(out_domain_hashes.data_ptr());
  p.out_active_mask = static_cast<uint8_t*>(out_active_mask.data_ptr());

  constexpr uint32_t kThreads = 128;
  const uint32_t blocks = static_cast<uint32_t>((n + kThreads - 1) / kThreads);
  LaunchKernel(blocks, kThreads, device_.unwrap())(state_canary_prepare_graph_decode_kernel, p);
}

}  // namespace canary

}  // namespace sglang
