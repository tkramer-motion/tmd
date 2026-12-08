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

#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "device_buffer.hpp"
#include "potential.hpp"
#include "vendored/dlpack.h"

namespace tmd {

// Pure C++/CUDA callback signature for zero-copy DLPack GPU tensor exchange.
//
// Tensor shapes and dtypes:
//   x      : [batches, M, 3], RealType on CUDA device (always non-null)
//   p      : [P],             RealType on CUDA device (nullptr if P == 0 or d_p
//   == nullptr) box    : [batches, 3, 3], RealType on CUDA device (always
//   non-null) du_dx  : [batches, M, 3], RealType on CUDA device (nullptr if
//   forces not requested) du_dp  : [P],             RealType on CUDA device
//   (nullptr if param grads not requested or P == 0) u      : [batches], double
//   on CUDA device (nullptr if energy not requested) stream : uintptr_t
//   representation of the active cudaStream_t
//
// Note: The callback (or the DLPack consumer it passes tensors to) takes
// ownership of calling each non-null DLManagedTensor::deleter. The underlying
// device memory remains owned by DLPackPotential and is valid only for the
// duration of the callback.
using DLPackCallback = std::function<void(
    DLManagedTensor *x, DLManagedTensor *p, DLManagedTensor *box,
    DLManagedTensor *du_dx, DLManagedTensor *du_dp, DLManagedTensor *u,
    std::uintptr_t stream_ptr)>;

template <typename RealType>
class DLPackPotential : public Potential<RealType> {

private:
  const int num_systems_;
  const int num_atoms_;
  const bool use_subset_;
  const int num_subset_atoms_;
  int device_id_;

  std::vector<int> h_atom_idxs_;
  DeviceBuffer<int> d_atom_idxs_;

  DeviceBuffer<RealType> d_sub_x_;
  DeviceBuffer<RealType> d_sub_du_dx_;
  DeviceBuffer<RealType> d_sub_du_dp_;
  DeviceBuffer<double> d_sub_u_;

  DLPackCallback callback_;

public:
  DLPackPotential(const int num_systems, const int num_atoms,
                  const std::vector<int> &atom_idxs, DLPackCallback callback);

  ~DLPackPotential() override;

  virtual void execute_device(const int batches, const int N, const int P,
                              const RealType *d_x, const RealType *d_p,
                              const RealType *d_box,
                              unsigned long long *d_du_dx,
                              unsigned long long *d_du_dp, __int128 *d_u,
                              cudaStream_t stream) override;

  virtual int num_systems() const override;

  int num_atoms() const;

  std::vector<int> get_atom_idxs() const;
};

} // namespace tmd
