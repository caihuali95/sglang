#pragma once

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For div_ceil, RuntimeCheck

#include <sgl_kernel/utils.cuh>  // For LaunchKernel, SGL_DEVICE
#include <sgl_kernel/warp.cuh>   // For device::warp::reduce_sum

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "canary_bindings.cuh"
#include "canary_common.cuh"
#include "canary_offsets.cuh"
#include <cstdint>
#include <cstdio>

namespace sglang {

namespace canary {

// Two warps per block give the wide KV fold more registers per thread
// at the same launch bounds. Keep the total number of workers unchanged.
constexpr uint32_t kVerifyBlockSize = 2 * device::kWarpThreads;
constexpr uint32_t kPersistentBlocks = (148 * 128) / kVerifyBlockSize;

struct VerifyKernelParams {
  // Label rows this launch verifies. Read-only.
  LabelRows labels;

  // Plan tensors.
  const void* verify_slot_indices;
  const int64_t* offsets;
  const int64_t* row_layout;
  int64_t* observations;
  int64_t first_slot;
  int64_t sink_tokens;
  int64_t storage_size;
  int64_t slot_limit;
  int32_t address_page_size;
  bool wide_ids;
  const int64_t* history_offsets;
  int32_t batch_size;
  int32_t token_shift;
  int64_t history_size;
  const int64_t* verify_expected_tokens;
  const int64_t* verify_expected_positions;
  const int64_t* verify_prev_slot_indices;
  const int32_t* verify_num_valid;
  const int32_t* verify_enable;
  int32_t verify_capacity;

  // Violation sink (ring + write_index + capacity + kernel_kind bundled in canary_common.cuh).
  ViolationSink violation_sink;

  // Health counters.
  int64_t* slot_run_counter;
  int64_t* kernel_run_counter;

  // Only the first num_sources handles are bound and read.
  RealKvSourceHandle sources[kMaxRealKvSources];
  int32_t num_sources;
  RealKvHashMode real_kv_hash_mode;
  bool skip_unknown_stored_token;
};

// Each lane borrows one packed row or one strided row of page numbers.
// An unavailable slot is a content check we cannot perform safely.
SGL_DEVICE int64_t read_physical_slot(const VerifyKernelParams& p, const int64_t* row, int64_t local) {
  const int64_t relative = row[2] + local;
  const int64_t unit = p.address_page_size;
  if (relative < 0 || row[0] < 0 || row[1] > p.storage_size) return kUnboundRow;
  if (unit == 1) {
    if (relative >= row[1] - row[0]) return kUnboundRow;
    const int64_t index = row[0] + relative;
    const int64_t slot = p.wide_ids ? static_cast<const int64_t*>(p.verify_slot_indices)[index]
                                    : static_cast<const int32_t*>(p.verify_slot_indices)[index];
    return slot >= p.first_slot && slot < p.slot_limit ? slot : kUnboundRow;
  }
  if (relative / unit >= row[1] - row[0]) return kUnboundRow;
  const int64_t index = row[0] + relative / unit;
  const int64_t block = p.wide_ids ? static_cast<const int64_t*>(p.verify_slot_indices)[index]
                                   : static_cast<const int32_t*>(p.verify_slot_indices)[index];
  if (block < 0 || block > (p.slot_limit - 1) / unit) return kUnboundRow;
  const int64_t slot = block * unit + relative % unit;
  return slot >= p.first_slot && slot < p.slot_limit ? slot : kUnboundRow;
}

// CHECK_FINGERPRINT: compare each row's fingerprint with its bytes. Off for the head
// pass, which runs before this forward's tail seals the rows it stamped.
template <bool CHECK_VERIFY_EXPECTED_TOKEN, bool CHECK_FINGERPRINT, bool COMPACT>
__global__
__launch_bounds__(kVerifyBlockSize, 8) void canary_verify_kernel(const VerifyKernelParams __grid_constant__ p) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = gridDim.x * blockDim.x;

  if (tid == 0) {
    atomicAdd(reinterpret_cast<unsigned long long*>(p.kernel_run_counter), 1ULL);
  }

  if (*p.verify_enable <= 0) {
    return;
  }

  const int32_t active = min(*p.verify_num_valid, p.verify_capacity);

  uint32_t local_active_count = 0;
  for (uint32_t entry_idx = tid; entry_idx < static_cast<uint32_t>(active); entry_idx += stride) {
    ++local_active_count;

    int64_t slot_idx, expected_position, prev_slot_idx;
    int64_t expected_input_id = -1;
    if constexpr (COMPACT) {
      const int32_t lane = find_req_id(p.offsets, p.batch_size, entry_idx);
      const int64_t local = entry_idx - p.offsets[lane];
      const auto* row = p.row_layout + 5 * lane;
      const int64_t gap = row[4];
      expected_position = row[3] + local + (local >= p.sink_tokens ? gap : 0);
      slot_idx = read_physical_slot(p, row, local);
      if constexpr (CHECK_FINGERPRINT) {
        // Borrowed IDs may now name a different, internally consistent prefix.
        // Only the terminal thread owns this lane's observation before sealing.
        if (p.observations && entry_idx + 1 == p.offsets[lane + 1]) {
          auto* result = p.observations + 2 * lane;
          if (result[0] == kObsStamped &&
              (slot_idx == kUnboundRow || compute_slot_hash(p.labels, slot_idx) != static_cast<uint64_t>(result[1]))) {
            result[0] = kObsIncomplete;
            result[1] = 0;
          }
        }
      }
      // The first token of a cropped window or a disjoint suffix has no
      // visible predecessor. Only logical position zero uses the anchor.
      const bool adjacent = local > 0 && !(gap && local == p.sink_tokens);
      prev_slot_idx =
          adjacent ? read_physical_slot(p, row, local - 1) : (expected_position == 0 ? -1 : kTokenToKvSlotPadding);
      if (prev_slot_idx == kUnboundRow) {
        prev_slot_idx = kTokenToKvSlotPadding;  // The predecessor reports its own missing row.
      }
      if constexpr (CHECK_VERIFY_EXPECTED_TOKEN) {
        const int64_t begin = p.history_offsets[lane];
        const int64_t end = p.history_offsets[lane + 1];
        const int64_t pos = expected_position + p.token_shift;
        if (begin >= 0 && end <= p.history_size && pos >= 0 && pos < end - begin) {
          expected_input_id = p.verify_expected_tokens[begin + pos];
        }
      }
    } else {
      slot_idx = static_cast<const int64_t*>(p.verify_slot_indices)[entry_idx];
      expected_position = p.verify_expected_positions[entry_idx];
      prev_slot_idx = p.verify_prev_slot_indices[entry_idx];
      if constexpr (CHECK_VERIFY_EXPECTED_TOKEN) {
        expected_input_id = p.verify_expected_tokens[entry_idx];
      }
    }

    // A sweep entry whose window row was evicted.
    if (slot_idx == kTokenToKvSlotPadding) {
      continue;
    }
    // A missing link prevents the chain check, not checks of the current row.
    const bool current_bound = slot_idx >= 0 && slot_idx < p.slot_limit;
    const bool prev_bound = prev_slot_idx >= -1 && prev_slot_idx < p.slot_limit;
    if (!current_bound || !prev_bound) {
      record_violation(
          p.violation_sink,
          ViolationRow{
              /* slot_idx = */ slot_idx,
              /* position = */ expected_position,
              /* stored_token = */ -1,
              /* expected_token = */ expected_input_id,
              /* stored_chain_hash = */ 0,
              /* expected_aux = */ prev_slot_idx,
              /* fail_reason_bits = */ static_cast<int64_t>(FailReason::kVerifyRowUnbound),
          });
      if (!current_bound) {
        continue;
      }
    }

    const int64_t* row = label_row(p.labels, slot_idx);
    const int64_t stored_token = row[kCanaryFieldToken];
    const int64_t stored_position = row[kCanaryFieldPosition];
    const int64_t stored_chain_hash = row[kCanaryFieldPrevHash];

    const bool prev_reachable = prev_bound && prev_slot_idx != kTokenToKvSlotPadding;
    const int64_t expected_chain_hash =
        prev_reachable ? static_cast<int64_t>(compute_slot_hash(p.labels, prev_slot_idx)) : stored_chain_hash;

    FailReason fail_reason_bits{};
    if (prev_reachable && stored_chain_hash != expected_chain_hash) {
      fail_reason_bits |= FailReason::kVerifyChainHashMismatch;
    }
    if constexpr (CHECK_VERIFY_EXPECTED_TOKEN) {
      const bool guessed = p.skip_unknown_stored_token && stored_token == kUnknownToken;
      if (expected_input_id != kUnknownToken && !guessed && stored_token != expected_input_id) {
        fail_reason_bits |= FailReason::kVerifyTokenMismatch;
      }
    }
    if (stored_position != expected_position) {
      fail_reason_bits |= FailReason::kVerifyPositionMismatch;
    }
    if constexpr (CHECK_FINGERPRINT) {
      const int64_t stored_real_kv_hash = row[kCanaryFieldRealKvHash];
      const int64_t expected_real_kv_hash =
          static_cast<int64_t>(real_kv_fold_sources(p.sources, p.num_sources, slot_idx, p.real_kv_hash_mode));
      if (stored_real_kv_hash != expected_real_kv_hash) {
        fail_reason_bits |= FailReason::kVerifyRealKvHashMismatch;
      }
    }

    if (fail_reason_bits != FailReason{}) {
      record_violation(
          p.violation_sink,
          ViolationRow{
              /* slot_idx = */ slot_idx,
              /* position = */ stored_position,
              /* stored_token = */ stored_token,
              /* expected_token = */ expected_input_id,
              /* stored_chain_hash = */ stored_chain_hash,
              /* expected_aux = */ expected_chain_hash,
              /* fail_reason_bits = */ static_cast<int64_t>(fail_reason_bits),
          });
    }
  }

  // Warp-size-agnostic block reduction so each CTA emits at most 1 atomicAdd
  // to slot_run_counter instead of one per 32-lane sub-group.
  constexpr uint32_t kNumSubgroups = kVerifyBlockSize / device::kWarpThreads;
  __shared__ uint32_t s_subgroup_counts[kNumSubgroups];
  const uint32_t warp_active_count = device::warp::reduce_sum<device::kWarpThreads>(local_active_count);
  const uint32_t subgroup_id = threadIdx.x / device::kWarpThreads;
  if ((threadIdx.x % device::kWarpThreads) == 0u) {
    s_subgroup_counts[subgroup_id] = warp_active_count;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t block_total = 0u;
    for (uint32_t i = 0; i < kNumSubgroups; ++i) {
      block_total += s_subgroup_counts[i];
    }
    if (block_total != 0u) {
      atomicAdd(
          reinterpret_cast<unsigned long long*>(p.slot_run_counter), static_cast<unsigned long long>(block_total));
    }
  }
}

template <bool CHECK_VERIFY_EXPECTED_TOKEN, bool CHECK_FINGERPRINT, bool COMPACT>
struct CanaryVerifyKernel {
  static void
  run(tvm::ffi::TensorView canary_buf,
      tvm::ffi::TensorView verify_slot_indices,
      tvm::ffi::TensorView verify_expected_tokens,
      tvm::ffi::Optional<tvm::ffi::TensorView> verify_expected_positions,
      tvm::ffi::Optional<tvm::ffi::TensorView> verify_prev_slot_indices,
      tvm::ffi::Optional<tvm::ffi::TensorView> offsets,
      tvm::ffi::Optional<tvm::ffi::TensorView> history_offsets,
      int32_t token_shift,
      tvm::ffi::Optional<tvm::ffi::TensorView> row_layout,
      tvm::ffi::Optional<tvm::ffi::TensorView> observations,
      int64_t first_slot,
      int64_t sink_tokens,
      int32_t address_page_size,
      bool wide_ids,
      int32_t reference_limit,
      tvm::ffi::TensorView verify_num_valid,
      tvm::ffi::TensorView verify_enable,
      int64_t kernel_kind,
      tvm::ffi::TensorView violation_ring,
      tvm::ffi::TensorView violation_write_index,
      tvm::ffi::TensorView slot_run_counter,
      tvm::ffi::TensorView kernel_run_counter,
      tvm::ffi::TensorView real_kv_buf_0,
      tvm::ffi::TensorView real_kv_buf_1,
      tvm::ffi::TensorView real_kv_buf_2,
      tvm::ffi::TensorView real_kv_buf_3,
      tvm::ffi::TensorView real_kv_source_params,
      int64_t num_sources,
      int64_t real_kv_hash_mode,
      bool skip_unknown_stored_token) {
    using namespace host;

    SymbolicSize N_verify = {"verify_capacity"};
    SymbolicDevice device_;
    device_.set_options<kDLGPU>();

    const LabelRows labels = match_label_rows(canary_buf, device_);

    if constexpr (COMPACT) {
      SymbolicSize lanes = {"lanes"};
      SymbolicSize boundaries = {"boundaries"};
      SymbolicSize history = {"history"};
      RuntimeCheck(offsets.has_value() && history_offsets.has_value(), "missing compact offsets");
      RuntimeCheck(row_layout.has_value(), "missing row layout");
      RuntimeCheck(address_page_size > 0 && first_slot > 0 && reference_limit > 0, "invalid physical read bounds");
      TensorMatcher({lanes, 5}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(row_layout.value());
      if (observations.has_value()) {
        TensorMatcher({lanes, 2}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(observations.value());
      }
      if (wide_ids) {
        TensorMatcher({N_verify}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(verify_slot_indices);
      } else {
        TensorMatcher({N_verify}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(verify_slot_indices);
      }
      TensorMatcher({boundaries})
          .with_dtype<int64_t>()
          .with_device<kDLGPU>(device_)
          .verify(offsets.value())
          .verify(history_offsets.value());
      TensorMatcher({history}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(verify_expected_tokens);
      RuntimeCheck(lanes.unwrap() > 0 && boundaries.unwrap() == lanes.unwrap() + 1, "invalid compact offsets");
    } else {
      RuntimeCheck(verify_expected_positions.has_value(), "missing sweep positions");
      RuntimeCheck(verify_prev_slot_indices.has_value(), "missing sweep predecessors");
      TensorMatcher({N_verify})
          .with_dtype<int64_t>()
          .with_device<kDLGPU>(device_)
          .verify(verify_slot_indices)
          .verify(verify_expected_tokens)
          .verify(verify_expected_positions.value())
          .verify(verify_prev_slot_indices.value());
    }
    RuntimeCheck(COMPACT || N_verify.unwrap() <= INT32_MAX, "verification count exceeds int32");
    TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(verify_num_valid);
    TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(verify_enable);

    TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(violation_write_index);
    SymbolicSize N_ring = {"ring_capacity"};
    TensorMatcher({N_ring, static_cast<int64_t>(kViolationFields)})
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(violation_ring);
    TensorMatcher({1})
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(slot_run_counter)
        .verify(kernel_run_counter);

    const int32_t verify_capacity = static_cast<int32_t>(N_verify.unwrap());
    const int32_t ring_capacity = static_cast<int32_t>(N_ring.unwrap());
    const DLDevice device = device_.unwrap();

    VerifyKernelParams p{};
    p.labels = labels;
    p.slot_limit = canary_buf.size(0) * canary_buf.size(1);
    p.verify_slot_indices = verify_slot_indices.data_ptr();
    if constexpr (COMPACT) {
      p.offsets = static_cast<const int64_t*>(offsets.value().data_ptr());
      p.history_offsets = static_cast<const int64_t*>(history_offsets.value().data_ptr());
      p.batch_size = static_cast<int32_t>(row_layout.value().shape()[0]);
      p.token_shift = token_shift;
      p.history_size = verify_expected_tokens.shape()[0];
      p.row_layout = static_cast<const int64_t*>(row_layout.value().data_ptr());
      p.observations = observations.has_value() ? static_cast<int64_t*>(observations.value().data_ptr()) : nullptr;
      p.first_slot = first_slot;
      p.sink_tokens = sink_tokens;
      p.storage_size = N_verify.unwrap();
      p.address_page_size = address_page_size;
      p.wide_ids = wide_ids;
    } else {
      p.verify_expected_positions = static_cast<const int64_t*>(verify_expected_positions.value().data_ptr());
      p.verify_prev_slot_indices = static_cast<const int64_t*>(verify_prev_slot_indices.value().data_ptr());
    }
    p.verify_expected_tokens = static_cast<const int64_t*>(verify_expected_tokens.data_ptr());
    p.verify_num_valid = static_cast<const int32_t*>(verify_num_valid.data_ptr());
    p.verify_enable = static_cast<const int32_t*>(verify_enable.data_ptr());
    p.verify_capacity = COMPACT ? reference_limit : verify_capacity;
    p.violation_sink.ring = static_cast<int64_t*>(violation_ring.data_ptr());
    p.violation_sink.write_index = static_cast<int32_t*>(violation_write_index.data_ptr());
    p.violation_sink.ring_capacity = ring_capacity;
    p.violation_sink.kernel_kind = static_cast<int32_t>(kernel_kind);
    p.slot_run_counter = static_cast<int64_t*>(slot_run_counter.data_ptr());
    p.kernel_run_counter = static_cast<int64_t*>(kernel_run_counter.data_ptr());

    match_real_kv_sources(
        p.sources,
        {real_kv_buf_0, real_kv_buf_1, real_kv_buf_2, real_kv_buf_3},
        real_kv_source_params,
        num_sources,
        device_);
    p.num_sources = static_cast<int32_t>(num_sources);
    p.real_kv_hash_mode = static_cast<RealKvHashMode>(real_kv_hash_mode);
    p.skip_unknown_stored_token = skip_unknown_stored_token;

    const uint32_t grid = kPersistentBlocks;
    LaunchKernel(grid, kVerifyBlockSize, device)(
        canary_verify_kernel<CHECK_VERIFY_EXPECTED_TOKEN, CHECK_FINGERPRINT, COMPACT>, p);
  }
};

struct TerminalHashVerifyParams {
  LabelRows draft_labels;
  int64_t num_draft_slots;
  LabelRows target_labels;
  int64_t num_target_slots;
  bool use_target_labels;
  const int64_t* draft_last_slots;
  const int64_t* target_last_slots;
  const int64_t* expected_hashes;
  const int64_t* positions;
  const uint8_t* active_mask;
  int32_t num_lanes;
  ViolationSink violation_sink;
  int64_t* slot_run_counter;
};

__global__ void canary_verify_terminal_hashes_kernel(const TerminalHashVerifyParams __grid_constant__ p) {
  const int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (b >= p.num_lanes || (p.active_mask != nullptr && p.active_mask[b] == 0)) {
    return;
  }
  const int64_t slot = p.draft_last_slots[b];
  const int64_t pos = p.positions[b];

  uint64_t expected = 0ULL;
  if (p.use_target_labels) {
    const int64_t t_slot = p.target_last_slots[b];
    if (t_slot <= 0 || t_slot >= p.num_target_slots) {
      record_violation(
          p.violation_sink,
          ViolationRow{
              /* slot_idx = */ slot,
              /* position = */ pos,
              /* stored_token = */ -1,
              /* expected_token = */ -1,
              /* stored_chain_hash = */ 0,
              /* expected_aux = */ 0,
              /* fail_reason_bits = */ static_cast<int64_t>(FailReason::kVerifyRowUnbound),
          });
      return;
    }
    expected = compute_slot_hash(p.target_labels, t_slot);
  } else {
    expected = static_cast<uint64_t>(p.expected_hashes[b]);
  }

  if (slot <= 0 || slot >= p.num_draft_slots) {
    record_violation(
        p.violation_sink,
        ViolationRow{
            /* slot_idx = */ slot,
            /* position = */ pos,
            /* stored_token = */ -1,
            /* expected_token = */ -1,
            /* stored_chain_hash = */ 0,
            /* expected_aux = */ static_cast<int64_t>(expected),
            /* fail_reason_bits = */ static_cast<int64_t>(FailReason::kVerifyRowUnbound),
        });
    return;
  }

  const int64_t* row = label_row(p.draft_labels, slot);
  const int64_t stored_tok = row[kCanaryFieldToken];
  const int64_t stored_pos = row[kCanaryFieldPosition];
  const uint64_t actual = compute_slot_hash(p.draft_labels, slot);

  FailReason fail{};
  if (stored_pos != pos) {
    fail |= FailReason::kVerifyPositionMismatch;
  }
  if (actual != expected) {
    fail |= FailReason::kVerifyChainHashMismatch;
  }
  if (p.slot_run_counter != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(p.slot_run_counter), 1ULL);
  }
  if (static_cast<int64_t>(fail) != 0) {
    record_violation(
        p.violation_sink,
        ViolationRow{
            /* slot_idx = */ slot,
            /* position = */ pos,
            /* stored_token = */ stored_tok,
            /* expected_token = */ -1,
            /* stored_chain_hash = */ static_cast<int64_t>(actual),
            /* expected_aux = */ static_cast<int64_t>(expected),
            /* fail_reason_bits = */ static_cast<int64_t>(fail),
        });
  }
}

inline void canary_verify_terminal_hashes_cuda(
    tvm::ffi::TensorView draft_canary_buf,
    tvm::ffi::TensorView draft_last_slots,
    tvm::ffi::TensorView positions,
    tvm::ffi::TensorView active_mask,
    const tvm::ffi::Optional<tvm::ffi::TensorView> expected_hashes,
    const tvm::ffi::Optional<tvm::ffi::TensorView> target_canary_buf,
    const tvm::ffi::Optional<tvm::ffi::TensorView> target_last_slots,
    int64_t kernel_kind,
    tvm::ffi::TensorView violation_ring,
    tvm::ffi::TensorView violation_write_index,
    tvm::ffi::TensorView slot_run_counter) {
  using namespace host;

  SymbolicSize num_lanes = {"num_lanes"};
  SymbolicSize ring_cap = {"ring_cap"};
  SymbolicDevice device_;
  device_.set_options<kDLGPU>();

  TensorMatcher({num_lanes}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(draft_last_slots);
  TensorMatcher({num_lanes}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(positions);
  TensorMatcher({num_lanes}).with_dtype<uint8_t>().with_device<kDLGPU>(device_).verify(active_mask);
  TensorMatcher({ring_cap, kViolationFields}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(violation_ring);
  TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(violation_write_index);
  TensorMatcher({1}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(slot_run_counter);

  const int32_t n = static_cast<int32_t>(num_lanes.unwrap());
  if (n <= 0) {
    return;
  }

  TerminalHashVerifyParams p{};
  p.draft_labels = match_label_rows(draft_canary_buf, device_);
  p.num_draft_slots = static_cast<int64_t>(draft_canary_buf.size(0)) * static_cast<int64_t>(draft_canary_buf.size(1));
  p.use_target_labels = target_canary_buf.has_value();
  if (p.use_target_labels) {
    RuntimeCheck(target_last_slots.has_value(), "target_last_slots required when target_canary_buf is set");
    TensorMatcher({num_lanes}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(target_last_slots.value());
    p.target_labels = match_label_rows(target_canary_buf.value(), device_);
    p.num_target_slots = static_cast<int64_t>(target_canary_buf.value().size(0)) *
                         static_cast<int64_t>(target_canary_buf.value().size(1));
    p.target_last_slots = static_cast<const int64_t*>(target_last_slots.value().data_ptr());
  } else {
    RuntimeCheck(expected_hashes.has_value(), "expected_hashes required when target_canary_buf is unset");
    TensorMatcher({num_lanes}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(expected_hashes.value());
    p.expected_hashes = static_cast<const int64_t*>(expected_hashes.value().data_ptr());
  }
  p.draft_last_slots = static_cast<const int64_t*>(draft_last_slots.data_ptr());
  p.positions = static_cast<const int64_t*>(positions.data_ptr());
  p.active_mask = static_cast<const uint8_t*>(active_mask.data_ptr());
  p.num_lanes = n;
  p.violation_sink.ring = static_cast<int64_t*>(violation_ring.data_ptr());
  p.violation_sink.write_index = static_cast<int32_t*>(violation_write_index.data_ptr());
  p.violation_sink.ring_capacity = static_cast<int32_t>(ring_cap.unwrap());
  p.violation_sink.kernel_kind = static_cast<int32_t>(kernel_kind);
  p.slot_run_counter = static_cast<int64_t*>(slot_run_counter.data_ptr());

  const uint32_t threads = 128;
  const uint32_t blocks = (static_cast<uint32_t>(n) + threads - 1) / threads;
  LaunchKernel(blocks, threads, device_.unwrap())(canary_verify_terminal_hashes_kernel, p);
}

}  // namespace canary

}  // namespace sglang

// Keep this device assertion enabled in release builds without changing other kernels.
#pragma push_macro("NDEBUG")
#pragma push_macro("assert")
#undef NDEBUG
#include <cassert>

namespace sglang {
namespace canary {

__global__ void canary_phase_check_kernel(
    int32_t* phase_ptr,
    const int32_t* enable_assert_ptr,
    int32_t expect_phase,
    int32_t next_phase,
    int32_t caller_tag) {
  const int32_t cur = *phase_ptr;
  if (*enable_assert_ptr != 0 && cur != expect_phase) {
    printf(
        "[SimplePhaseChecker FAIL] caller_tag=%d expect=%d next=%d actual=%d\n",
        caller_tag,
        expect_phase,
        next_phase,
        cur);
    assert(cur == expect_phase && "SimplePhaseChecker: phase mismatch");
  }
  *phase_ptr = next_phase;
}

#pragma pop_macro("assert")
#pragma pop_macro("NDEBUG")

inline void canary_phase_check_cuda(
    tvm::ffi::TensorView phase,
    tvm::ffi::TensorView enable_assert,
    int64_t expect_phase,
    int64_t next_phase,
    int64_t caller_tag) {
  using namespace host;

  SymbolicDevice device_;
  device_.set_options<kDLGPU>();
  TensorMatcher({}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(phase);
  TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(enable_assert);

  LaunchKernel(1, 1, device_.unwrap())(
      canary_phase_check_kernel,
      static_cast<int32_t*>(phase.data_ptr()),
      static_cast<const int32_t*>(enable_assert.data_ptr()),
      static_cast<int32_t>(expect_phase),
      static_cast<int32_t>(next_phase),
      static_cast<int32_t>(caller_tag));
}

}  // namespace canary

}  // namespace sglang
