# Copyright 2026, TMD Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""PyTorch / DLPack Potential bridge for TMD.

Provides :class:`TorchPotential`, a :class:`~tmd.potentials.potential.Potential`
subclass that executes any differentiable PyTorch energy model (such as HyFF)
directly inside TMD's GPU ``Context`` / ``BoundPotential`` / ``SummedPotential``
via zero-copy DLPack tensor exchange on TMD's active CUDA stream.
"""

from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, overload

import numpy as np
from numpy.typing import NDArray

from tmd.lib import custom_ops

from .potential import (
    GpuImplWrapper_f32,
    GpuImplWrapper_f64,
    Potential,
    Precision,
)
from .types import Box, Conf, Params

# Type aliases (avoid importing torch at module import time)
TorchEnergyFn = Callable[[Any, Optional[Any], Any], Any]
TorchEnergyAndForceFn = Callable[[Any, Optional[Any], Any], tuple[Any, Any]]


def _import_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required to use TorchPotential. Install PyTorch (e.g. `pip install torch`)."
        ) from exc
    return torch


def _normalize_atom_idxs(num_atoms: int, atom_idxs: Optional[NDArray[np.int32]]) -> NDArray[np.int32]:
    if atom_idxs is None:
        return np.empty(0, dtype=np.int32)
    arr = np.asarray(atom_idxs, dtype=np.int32).reshape(-1)
    if arr.size > 0:
        if np.any(arr < 0) or np.any(arr >= num_atoms):
            raise ValueError(f"atom_idxs out of bounds for num_atoms={num_atoms}: {arr}")
        if len(np.unique(arr)) != len(arr):
            raise ValueError(f"atom_idxs must not contain duplicates: {arr}")
    return np.ascontiguousarray(arr, dtype=np.int32)


def make_dlpack_callback(
    energy_fn: TorchEnergyFn,
    force_fn: Optional[TorchEnergyAndForceFn] = None,
) -> Callable[..., None]:
    """Build the DLPack callback invoked by C++ ``DLPackPotential::execute_device``.

    The callback signature matches ``tmd::DLPackCallback`` exposed by pybind11:
        ``(x_cap, p_cap, box_cap, du_dx_cap, du_dp_cap, u_cap, stream_ptr)``

    Parameters
    ----------
    energy_fn:
        Callable ``(x, params, box) -> u`` operating on PyTorch tensors:
          * ``x``: ``(batches, M, 3)`` coordinates in nm
          * ``params``: ``(P,)`` parameters or ``None``
          * ``box``: ``(batches, 3, 3)`` box vectors in nm
        Must return ``u`` of shape ``(batches,)`` (or scalar when ``batches == 1``)
        in kJ/mol.
    force_fn:
        Optional fast-path callable ``(x, params, box) -> (u, du_dx)`` returning
        both energy (kJ/mol) and ``du_dx`` (kJ/mol/nm, i.e. ``-forces``) directly.
        Used when ``du_dx`` is requested and ``du_dp`` is not requested.
    """
    torch = _import_torch()

    def _callback(
        x_cap: Any,
        p_cap: Any,
        box_cap: Any,
        du_dx_cap: Any,
        du_dp_cap: Any,
        u_cap: Any,
        stream_ptr: int,
    ) -> None:
        if stream_ptr != 0 and torch.cuda.is_available():
            stream_ctx: Any = torch.cuda.stream(torch.cuda.ExternalStream(stream_ptr))
        else:
            stream_ctx = nullcontext()

        with stream_ctx:
            x = torch.from_dlpack(x_cap)
            p = torch.from_dlpack(p_cap) if p_cap is not None else None
            box = torch.from_dlpack(box_cap)
            out_du_dx = torch.from_dlpack(du_dx_cap) if du_dx_cap is not None else None
            out_du_dp = torch.from_dlpack(du_dp_cap) if du_dp_cap is not None else None
            out_u = torch.from_dlpack(u_cap) if u_cap is not None else None

            need_du_dx = out_du_dx is not None
            need_du_dp = out_du_dp is not None and p is not None
            need_u = out_u is not None

            if not (need_du_dx or need_du_dp or need_u):
                return

            if not need_du_dx and not need_du_dp:
                with torch.no_grad():
                    u = energy_fn(x, p, box)
                if out_u is not None:
                    out_u.copy_(u.detach().to(dtype=out_u.dtype).reshape_as(out_u))
                return

            if force_fn is not None and not need_du_dp:
                u, du_dx = force_fn(x, p, box)
                if out_u is not None:
                    out_u.copy_(u.detach().to(dtype=out_u.dtype).reshape_as(out_u))
                if out_du_dx is not None:
                    out_du_dx.copy_(du_dx.detach().to(dtype=out_du_dx.dtype).reshape_as(out_du_dx))
                return

            with torch.enable_grad():
                x_in = x.detach().requires_grad_(need_du_dx)
                p_in = p.detach().requires_grad_(need_du_dp) if p is not None else None
                u = energy_fn(x_in, p_in, box)
                u_sum = u.sum()

                grad_inputs = []
                if need_du_dx:
                    grad_inputs.append(x_in)
                if need_du_dp and p_in is not None:
                    grad_inputs.append(p_in)

                grads = torch.autograd.grad(
                    u_sum,
                    grad_inputs,
                    create_graph=False,
                    retain_graph=False,
                    allow_unused=True,
                )

            idx = 0
            if out_du_dx is not None:
                g_x = grads[idx]
                idx += 1
                if g_x is not None:
                    out_du_dx.copy_(g_x.detach().to(dtype=out_du_dx.dtype).reshape_as(out_du_dx))
                else:
                    out_du_dx.zero_()

            if out_du_dp is not None and p is not None:
                g_p = grads[idx]
                if g_p is not None:
                    out_du_dp.copy_(g_p.detach().to(dtype=out_du_dp.dtype).reshape_as(out_du_dp))
                else:
                    out_du_dp.zero_()

            if out_u is not None:
                out_u.copy_(u.detach().to(dtype=out_u.dtype).reshape_as(out_u))

    return _callback


@dataclass
class TorchPotential(Potential):
    """Differentiable PyTorch Potential backed by C++/CUDA ``DLPackPotential``.

    Parameters
    ----------
    num_atoms:
        Total number of atoms ``N`` in the full TMD system.
    energy_fn:
        PyTorch callable ``(x_nm, params, box_nm) -> u_kj`` operating on
        ``x_nm`` of shape ``(batches, M, 3)`` (where ``M = len(atom_idxs)`` if
        ``atom_idxs`` is provided, else ``N``).
    atom_idxs:
        Optional 1D int32 array of subset atom indices (e.g., real ligand atoms
        in an ML/MM system). When provided, only those ``M`` atoms are gathered
        on GPU and passed to ``energy_fn``, and their forces are scattered back
        into TMD's full ``(N, 3)`` force buffer via fixed-point ``atomicAdd``.
    num_systems:
        Number of batched systems (default ``1``).
    force_fn:
        Optional fast-path ``(x_nm, params, box_nm) -> (u_kj, du_dx_kj_per_nm)``
        for models that return analytical/compiled forces directly.
    """

    num_atoms: int
    energy_fn: TorchEnergyFn
    atom_idxs: Optional[NDArray[np.int32]] = None
    num_systems: int = 1
    force_fn: Optional[TorchEnergyAndForceFn] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.num_atoms < 1:
            raise ValueError(f"num_atoms must be >= 1, got {self.num_atoms}")
        if self.num_systems < 1:
            raise ValueError(f"num_systems must be >= 1, got {self.num_systems}")
        self._normalized_atom_idxs = _normalize_atom_idxs(self.num_atoms, self.atom_idxs)

    @property
    def subset_idxs(self) -> NDArray[np.int32]:
        return self._normalized_atom_idxs

    @property
    def num_subset_atoms(self) -> int:
        return int(self._normalized_atom_idxs.size) if self._normalized_atom_idxs.size > 0 else self.num_atoms

    def make_callback(self) -> Callable[..., None]:
        return make_dlpack_callback(self.energy_fn, force_fn=self.force_fn)

    def __call__(self, conf: Conf, params: Params, box: Box) -> float:
        _, _, u = self.execute_host(
            np.asarray(conf),
            np.asarray(params) if params is not None else np.empty(0, dtype=np.float64),
            np.asarray(box) if box is not None else np.eye(3, dtype=np.float64) * 10.0,
            compute_du_dx=False,
            compute_du_dp=False,
            compute_u=True,
        )
        assert u is not None
        return float(u)

    def execute_host(
        self,
        conf: NDArray,
        params: Optional[NDArray],
        box: NDArray,
        compute_du_dx: bool = True,
        compute_du_dp: bool = False,
        compute_u: bool = True,
        device: Optional[str] = None,
    ) -> tuple[Optional[NDArray[np.float64]], Optional[NDArray[np.float64]], Optional[float | NDArray[np.float64]]]:
        """Evaluate energy and gradients via PyTorch on CPU or GPU without requiring custom_ops.

        Accepts either single-system ``(N, 3)`` or batched ``(B, N, 3)`` coordinates,
        matching TMD's ``Potential.execute`` / ``execute_batch`` shapes and returning
        full-system ``du_dx`` (with zeros outside ``atom_idxs``).
        """
        torch = _import_torch()

        coords_np = np.asarray(conf, dtype=np.float64)
        single = coords_np.ndim == 2
        if single:
            coords_np = coords_np[None, :, :]
        if coords_np.ndim != 3 or coords_np.shape[1] != self.num_atoms or coords_np.shape[2] != 3:
            raise ValueError(f"Expected coords shape ([B,] {self.num_atoms}, 3), got {conf.shape}")

        batches = coords_np.shape[0]
        box_np = np.asarray(box, dtype=np.float64)
        if box_np.ndim == 2:
            box_np = np.broadcast_to(box_np[None, :, :], (batches, 3, 3)).copy()

        use_subset = self._normalized_atom_idxs.size > 0
        sub_coords_np = coords_np[:, self._normalized_atom_idxs, :] if use_subset else coords_np

        p_np: Optional[NDArray[np.float64]] = None
        if params is not None:
            p_arr = np.asarray(params, dtype=np.float64).reshape(-1)
            if p_arr.size > 0:
                p_np = p_arr

        target_device = torch.device(device) if device is not None else torch.device("cpu")

        x_t = torch.as_tensor(np.ascontiguousarray(sub_coords_np), dtype=torch.float64, device=target_device)
        box_t = torch.as_tensor(np.ascontiguousarray(box_np), dtype=torch.float64, device=target_device)
        p_t = (
            torch.as_tensor(np.ascontiguousarray(p_np), dtype=torch.float64, device=target_device)
            if p_np is not None
            else None
        )

        # Exercise the exact same DLPack callback path used by C++ DLPackPotential!
        x_cap = torch.utils.dlpack.to_dlpack(x_t)
        p_cap = torch.utils.dlpack.to_dlpack(p_t) if p_t is not None else None
        box_cap = torch.utils.dlpack.to_dlpack(box_t)

        out_du_dx_t = torch.zeros_like(x_t) if compute_du_dx else None
        out_du_dp_t = torch.zeros_like(p_t) if (compute_du_dp and p_t is not None) else None
        out_u_t = torch.zeros((batches,), dtype=torch.float64, device=target_device) if compute_u else None

        cb = self.make_callback()
        cb(
            x_cap,
            p_cap,
            box_cap,
            torch.utils.dlpack.to_dlpack(out_du_dx_t) if out_du_dx_t is not None else None,
            torch.utils.dlpack.to_dlpack(out_du_dp_t) if out_du_dp_t is not None else None,
            torch.utils.dlpack.to_dlpack(out_u_t) if out_u_t is not None else None,
            0,
        )

        du_dx_out: Optional[NDArray[np.float64]] = None
        if out_du_dx_t is not None:
            sub_grad = out_du_dx_t.detach().cpu().numpy()
            if use_subset:
                full_grad = np.zeros((batches, self.num_atoms, 3), dtype=np.float64)
                full_grad[:, self._normalized_atom_idxs, :] = sub_grad
            else:
                full_grad = sub_grad
            du_dx_out = full_grad[0] if single else full_grad

        du_dp_out: Optional[NDArray[np.float64]] = None
        if compute_du_dp:
            if out_du_dp_t is not None:
                du_dp_out = out_du_dp_t.detach().cpu().numpy()
            else:
                du_dp_out = np.empty(0, dtype=np.float64)

        u_out: Optional[float | NDArray[np.float64]] = None
        if out_u_t is not None:
            u_arr = out_u_t.detach().cpu().numpy()
            u_out = float(u_arr[0]) if single else u_arr

        return du_dx_out, du_dp_out, u_out

    @overload
    def to_gpu(self, precision: type[np.float32]) -> GpuImplWrapper_f32: ...

    @overload
    def to_gpu(self, precision: type[np.float64]) -> GpuImplWrapper_f64: ...

    def to_gpu(self, precision: Precision) -> GpuImplWrapper_f32 | GpuImplWrapper_f64:
        cb = self.make_callback()
        if precision == np.float32:
            impl_f32 = custom_ops.DLPackPotential_f32(
                self.num_systems,
                self.num_atoms,
                self._normalized_atom_idxs,
                cb,
            )
            return GpuImplWrapper_f32(impl_f32)
        elif precision == np.float64:
            impl_f64 = custom_ops.DLPackPotential_f64(
                self.num_systems,
                self.num_atoms,
                self._normalized_atom_idxs,
                cb,
            )
            return GpuImplWrapper_f64(impl_f64)
        else:
            raise ValueError(f"Unsupported precision: {precision}")

    def combine(self, other_pot):
        if not isinstance(other_pot, TorchPotential):
            raise TypeError("Other potential must be a TorchPotential")
        if self.num_atoms != other_pot.num_atoms:
            raise ValueError(f"Potentials must have same num_atoms: {self.num_atoms} != {other_pot.num_atoms}")
        if not np.array_equal(self._normalized_atom_idxs, other_pot._normalized_atom_idxs):
            raise ValueError("Cannot combine TorchPotentials with different atom_idxs")
        if self.energy_fn is not other_pot.energy_fn or self.force_fn is not other_pot.force_fn:
            raise ValueError("Cannot combine TorchPotentials with different energy_fn/force_fn")
        return TorchPotential(
            num_atoms=self.num_atoms,
            energy_fn=self.energy_fn,
            atom_idxs=self._normalized_atom_idxs.copy() if self._normalized_atom_idxs.size > 0 else None,
            num_systems=self.num_systems + other_pot.num_systems,
            force_fn=self.force_fn,
        )
