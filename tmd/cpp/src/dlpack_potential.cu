// Copyright 2026, TMD Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

#include "dlpack_potential.hpp"
#include "fixed_point.hpp"
#include "gpu_utils.cuh"
#include "k_fixed_point.cuh"
#include "kernel_utils.cuh"
#include "math_utils.cuh"

namespace tmd {

namespace {

struct DLPackTensorHolder {
  DLManagedTensor managed;
  int64_t shape[3];
  int64_t strides[3];
};

void dlpack_holder_deleter(DLManagedTensor *self) {
  if (self != nullptr && self->manager_ctx != nullptr) {
    auto *holder = static_cast<DLPackTensorHolder *>(self->manager_ctx);
    delete holder;
  }
}

template <typename T> constexpr DLDataType get_dl_dtype();

template <> constexpr DLDataType get_dl_dtype<float>() {
  return DLDataType{static_cast<uint8_t>(kDLFloat), 32, 1};
}

template <> constexpr DLDataType get_dl_dtype<double>() {
  return DLDataType{static_cast<uint8_t>(kDLFloat), 64, 1};
}

template <typename T>
DLManagedTensor *make_dl_managed_tensor(T *data, const int device_id,
                                        std::initializer_list<int64_t> dims) {
  auto *holder = new DLPackTensorHolder();
  const int32_t ndim = static_cast<int32_t>(dims.size());

  int32_t i = 0;
  for (const int64_t d : dims) {
    holder->shape[i] = d;
    i++;
  }

  // Row-major contiguous strides
  int64_t stride = 1;
  for (int32_t axis = ndim - 1; axis >= 0; axis--) {
    holder->strides[axis] = stride;
    stride *= holder->shape[axis];
  }

  holder->managed.dl_tensor.data = static_cast<void *>(data);
  holder->managed.dl_tensor.device =
      DLDevice{kDLCUDA, static_cast<int32_t>(device_id)};
  holder->managed.dl_tensor.ndim = ndim;
  holder->managed.dl_tensor.dtype = get_dl_dtype<T>();
  holder->managed.dl_tensor.shape = holder->shape;
  holder->managed.dl_tensor.strides = holder->strides;
  holder->managed.dl_tensor.byte_offset = 0;
  holder->managed.manager_ctx = holder;
  holder->managed.deleter = &dlpack_holder_deleter;

  return &holder->managed;
}

template <typename RealType>
void __global__ k_gather_subset_coords(const int batches, const int N,
                                       const int M,
                                       const int *__restrict__ d_atom_idxs,
                                       const RealType *__restrict__ d_x,
                                       RealType *__restrict__ d_sub_x) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = batches * M * 3;
  if (idx >= total) {
    return;
  }
  const int d = idx % 3;
  const int rem = idx / 3;
  const int m = rem % M;
  const int b = rem / M;

  const int atom_idx = d_atom_idxs[m];
  d_sub_x[idx] = d_x[(b * N + atom_idx) * 3 + d];
}

template <typename RealType>
void __global__ k_scatter_add_du_dx(const int batches, const int N, const int M,
                                    const bool use_subset,
                                    const int *__restrict__ d_atom_idxs,
                                    const RealType *__restrict__ d_sub_du_dx,
                                    unsigned long long *__restrict__ d_du_dx) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = batches * M * 3;
  if (idx >= total) {
    return;
  }
  const int d = idx % 3;
  const int rem = idx / 3;
  const int m = rem % M;
  const int b = rem / M;

  const int atom_idx = use_subset ? d_atom_idxs[m] : m;
  const int dst_idx = (b * N + atom_idx) * 3 + d;
  atomicAdd(d_du_dx + dst_idx,
            FLOAT_TO_FIXED_BONDED<RealType>(d_sub_du_dx[idx]));
}

template <typename RealType>
void __global__ k_add_du_dp(const int P,
                            const RealType *__restrict__ d_sub_du_dp,
                            unsigned long long *__restrict__ d_du_dp) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= P) {
    return;
  }
  atomicAdd(d_du_dp + idx, FLOAT_TO_FIXED<RealType>(d_sub_du_dp[idx]));
}

void __global__ k_write_energy(const int batches,
                               const double *__restrict__ d_sub_u,
                               __int128 *__restrict__ d_u) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= batches) {
    return;
  }
  // Overwrite (do not +=): single-system MonteCarloBarostat does not zero
  // d_u_buffer_ between moves, matching EnergyAccumulator::sum_device.
  d_u[b] = FLOAT_TO_FIXED_ENERGY<double>(d_sub_u[b]);
}

} // namespace

template <typename RealType>
DLPackPotential<RealType>::DLPackPotential(const int num_systems,
                                           const int num_atoms,
                                           const std::vector<int> &atom_idxs,
                                           DLPackCallback callback)
    : num_systems_(num_systems), num_atoms_(num_atoms),
      use_subset_(!atom_idxs.empty()),
      num_subset_atoms_(atom_idxs.empty() ? num_atoms
                                          : static_cast<int>(atom_idxs.size())),
      device_id_(0), h_atom_idxs_(atom_idxs), d_atom_idxs_(), d_sub_x_(),
      d_sub_du_dx_(), d_sub_du_dp_(), d_sub_u_(),
      callback_(std::move(callback)) {
  if (num_systems_ < 1) {
    throw std::runtime_error("DLPackPotential: num_systems must be >= 1, got " +
                             std::to_string(num_systems_));
  }
  if (num_atoms_ < 1) {
    throw std::runtime_error("DLPackPotential: num_atoms must be >= 1, got " +
                             std::to_string(num_atoms_));
  }
  if (!callback_) {
    throw std::runtime_error("DLPackPotential: callback must not be null");
  }

  if (use_subset_) {
    std::unordered_set<int> seen;
    seen.reserve(h_atom_idxs_.size());
    for (const int idx : h_atom_idxs_) {
      if (idx < 0 || idx >= num_atoms_) {
        throw std::runtime_error("DLPackPotential: atom index out of bounds: " +
                                 std::to_string(idx) + " for num_atoms=" +
                                 std::to_string(num_atoms_));
      }
      if (!seen.insert(idx).second) {
        throw std::runtime_error("DLPackPotential: duplicate atom index: " +
                                 std::to_string(idx));
      }
    }
    d_atom_idxs_.realloc(h_atom_idxs_.size());
    d_atom_idxs_.copy_from(h_atom_idxs_.data());
    d_sub_x_.realloc(static_cast<size_t>(num_systems_) *
                     static_cast<size_t>(num_subset_atoms_) * 3);
  }

  d_sub_du_dx_.realloc(static_cast<size_t>(num_systems_) *
                       static_cast<size_t>(num_subset_atoms_) * 3);
  d_sub_u_.realloc(static_cast<size_t>(num_systems_));

  gpuErrchk(cudaGetDevice(&device_id_));
}

template <typename RealType> DLPackPotential<RealType>::~DLPackPotential() {}

template <typename RealType>
void DLPackPotential<RealType>::execute_device(
    const int batches, const int N, const int P, const RealType *d_x,
    const RealType *d_p, const RealType *d_box, unsigned long long *d_du_dx,
    unsigned long long *d_du_dp, __int128 *d_u, cudaStream_t stream) {
  if (N != num_atoms_) {
    throw std::runtime_error("DLPackPotential::execute_device(): expected N=" +
                             std::to_string(num_atoms_) +
                             ", got N=" + std::to_string(N));
  }
  if (batches < 1) {
    throw std::runtime_error(
        "DLPackPotential::execute_device(): batches must be >= 1");
  }
  if (!d_du_dx && !d_du_dp && !d_u) {
    return;
  }

  const int M = num_subset_atoms_;
  const size_t coord_elems =
      static_cast<size_t>(batches) * static_cast<size_t>(M) * 3;
  const int tpb = DEFAULT_THREADS_PER_BLOCK;

  // Prepare input coordinates tensor (subset gather or direct view)
  RealType *x_ptr = nullptr;
  if (use_subset_) {
    if (d_sub_x_.length < coord_elems) {
      d_sub_x_.realloc(coord_elems);
    }
    const int blocks = ceil_divide(static_cast<int>(coord_elems), tpb);
    k_gather_subset_coords<RealType><<<blocks, tpb, 0, stream>>>(
        batches, N, M, d_atom_idxs_.data, d_x, d_sub_x_.data);
    gpuErrchk(cudaPeekAtLastError());
    x_ptr = d_sub_x_.data;
  } else {
    // DLPack DLTensor::data is non-const void*; callback treats input as
    // read-only.
    x_ptr = const_cast<RealType *>(d_x);
  }

  RealType *p_ptr =
      (P > 0 && d_p != nullptr) ? const_cast<RealType *>(d_p) : nullptr;
  RealType *box_ptr = const_cast<RealType *>(d_box);

  // Prepare output buffers (zeroed asynchronously on stream)
  RealType *du_dx_ptr = nullptr;
  if (d_du_dx != nullptr) {
    if (d_sub_du_dx_.length < coord_elems) {
      d_sub_du_dx_.realloc(coord_elems);
    }
    gpuErrchk(cudaMemsetAsync(d_sub_du_dx_.data, 0,
                              coord_elems * sizeof(RealType), stream));
    du_dx_ptr = d_sub_du_dx_.data;
  }

  RealType *du_dp_ptr = nullptr;
  if (d_du_dp != nullptr && P > 0) {
    const size_t p_elems = static_cast<size_t>(P);
    if (d_sub_du_dp_.length < p_elems) {
      d_sub_du_dp_.realloc(p_elems);
    }
    gpuErrchk(cudaMemsetAsync(d_sub_du_dp_.data, 0, p_elems * sizeof(RealType),
                              stream));
    du_dp_ptr = d_sub_du_dp_.data;
  }

  double *u_ptr = nullptr;
  if (d_u != nullptr) {
    const size_t b_elems = static_cast<size_t>(batches);
    if (d_sub_u_.length < b_elems) {
      d_sub_u_.realloc(b_elems);
    }
    gpuErrchk(
        cudaMemsetAsync(d_sub_u_.data, 0, b_elems * sizeof(double), stream));
    u_ptr = d_sub_u_.data;
  }

  gpuErrchk(cudaGetDevice(&device_id_));

  DLManagedTensor *x_dl = make_dl_managed_tensor<RealType>(
      x_ptr, device_id_,
      {static_cast<int64_t>(batches), static_cast<int64_t>(M), 3});
  DLManagedTensor *p_dl =
      p_ptr != nullptr ? make_dl_managed_tensor<RealType>(
                             p_ptr, device_id_, {static_cast<int64_t>(P)})
                       : nullptr;
  DLManagedTensor *box_dl = make_dl_managed_tensor<RealType>(
      box_ptr, device_id_, {static_cast<int64_t>(batches), 3, 3});
  DLManagedTensor *du_dx_dl =
      du_dx_ptr != nullptr
          ? make_dl_managed_tensor<RealType>(
                du_dx_ptr, device_id_,
                {static_cast<int64_t>(batches), static_cast<int64_t>(M), 3})
          : nullptr;
  DLManagedTensor *du_dp_dl =
      du_dp_ptr != nullptr
          ? make_dl_managed_tensor<RealType>(du_dp_ptr, device_id_,
                                             {static_cast<int64_t>(P)})
          : nullptr;
  DLManagedTensor *u_dl =
      u_ptr != nullptr ? make_dl_managed_tensor<double>(
                             u_ptr, device_id_, {static_cast<int64_t>(batches)})
                       : nullptr;

  const auto stream_ptr = reinterpret_cast<std::uintptr_t>(stream);
  callback_(x_dl, p_dl, box_dl, du_dx_dl, du_dp_dl, u_dl, stream_ptr);

  // Accumulate outputs back into TMD's fixed-point buffers on the same stream
  if (d_du_dx != nullptr) {
    const int blocks = ceil_divide(static_cast<int>(coord_elems), tpb);
    k_scatter_add_du_dx<RealType><<<blocks, tpb, 0, stream>>>(
        batches, N, M, use_subset_, use_subset_ ? d_atom_idxs_.data : nullptr,
        d_sub_du_dx_.data, d_du_dx);
    gpuErrchk(cudaPeekAtLastError());
  }

  if (d_du_dp != nullptr && P > 0) {
    const int blocks = ceil_divide(P, tpb);
    k_add_du_dp<RealType>
        <<<blocks, tpb, 0, stream>>>(P, d_sub_du_dp_.data, d_du_dp);
    gpuErrchk(cudaPeekAtLastError());
  }

  if (d_u != nullptr) {
    const int blocks = ceil_divide(batches, tpb);
    k_write_energy<<<blocks, tpb, 0, stream>>>(batches, d_sub_u_.data, d_u);
    gpuErrchk(cudaPeekAtLastError());
  }
}

template <typename RealType>
int DLPackPotential<RealType>::num_systems() const {
  return num_systems_;
}

template <typename RealType> int DLPackPotential<RealType>::num_atoms() const {
  return num_atoms_;
}

template <typename RealType>
std::vector<int> DLPackPotential<RealType>::get_atom_idxs() const {
  return h_atom_idxs_;
}

template class DLPackPotential<double>;
template class DLPackPotential<float>;

} // namespace tmd
