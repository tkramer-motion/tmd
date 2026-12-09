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

"""HyFF machine-learning force field adapter and ML/MM system builders for TMD.

Supports:
  * Electronic-state extraction (atomic numbers, formal charge, spin multiplicity)
    from RDKit molecules for OMol25-trained HyFF models.
  * Wrapping Tencent-Hunyuan's ``hyff`` package (or any PyTorch ML potential
    conforming to :class:`MLPotentialBackend`) into a zero-copy
    :class:`~tmd.potentials.torch_potential.TorchPotential`.
  * Stripping dummy atoms at ``SingleTopology`` end-states (``lambda=0`` / ``lambda=1``)
    and unwrapping molecules across periodic boundaries.
  * Building mechanical-embedding ML/MM endpoint systems where host-host and
    host-ligand nonbonded interactions remain on TMD's CUDA MM kernels while the
    ligand intramolecular potential interpolates from classical MM (including
    TMD's as-simulated intramolecular reaction-field pairlist) to gas-phase HyFF:

        U(lam_ml, x) = U_MM_host_and_ixn(x)
                     + (1 - lam_ml) * U_MM_lig_intra(x_lig)
                     + lam_ml * (U_HyFF(x_lig) - E_offset)

    Note: Because TMD uses reaction-field electrostatics for intramolecular 1-4+
    pairs while HyFF evaluates gas-phase Coulomb electrostatics, strongly polar
    zwitterions can experience a small reaction-field self-term offset between
    the classical and mechanical-embedding states.
"""

import contextlib
import warnings
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem

from tmd.potentials.potential import BoundPotential
from tmd.potentials.torch_potential import TorchPotential

# Unit conversion constants
NM_TO_ANGSTROM: float = 10.0
ANGSTROM_TO_NM: float = 0.1
# Exact CODATA 2018: e (1.602176634e-19 C) * N_A (6.02214076e23 mol^-1) / 1000
EV_TO_KJ_MOL: float = 96.48533212331002
KJ_MOL_TO_EV: float = 1.0 / EV_TO_KJ_MOL
EV_PER_ANGSTROM_TO_KJ_MOL_PER_NM: float = EV_TO_KJ_MOL * NM_TO_ANGSTROM


def _import_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for HyFF ML/MM potentials. Install PyTorch (e.g. `pip install torch`)."
        ) from exc
    return torch


def get_mol_electronic_state(
    mol: Chem.Mol,
    total_charge: Optional[int] = None,
    multiplicity: Optional[int] = None,
) -> tuple[NDArray[np.int64], int, int]:
    """Extract ``(atomic_numbers, total_charge, spin_multiplicity)`` from an RDKit molecule."""
    atomic_numbers = np.array([atom.GetAtomicNum() for atom in mol.GetAtoms()], dtype=np.int64)
    if total_charge is None:
        total_charge = int(Chem.GetFormalCharge(mol))
    if multiplicity is None:
        num_unpaired = sum(int(atom.GetNumRadicalElectrons()) for atom in mol.GetAtoms())
        multiplicity = 1 + num_unpaired
    if multiplicity < 1:
        raise ValueError(f"Spin multiplicity must be >= 1, got {multiplicity}")
    return atomic_numbers, int(total_charge), int(multiplicity)


def get_mol_bond_indices(mol: Chem.Mol) -> NDArray[np.int32]:
    """Return ``(n_bonds, 2)`` int32 array of covalent bond indices in ``mol``."""
    bonds = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in mol.GetBonds()]
    if not bonds:
        return np.empty((0, 2), dtype=np.int32)
    return np.asarray(bonds, dtype=np.int32)


def _compute_bfs_edges(n_atoms: int, bond_idxs: NDArray[np.int32]) -> list[tuple[int, int]]:
    """Compute a spanning-forest BFS traversal order ``(parent, child)`` for PBC unwrapping."""
    if bond_idxs.size == 0 or n_atoms <= 1:
        return []
    adj: list[list[int]] = [[] for _ in range(n_atoms)]
    for i, j in bond_idxs:
        adj[int(i)].append(int(j))
        adj[int(j)].append(int(i))

    visited = [False] * n_atoms
    bfs_edges: list[tuple[int, int]] = []
    for root in range(n_atoms):
        if visited[root]:
            continue
        visited[root] = True
        q: deque[int] = deque([root])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    bfs_edges.append((u, v))
                    q.append(v)
    return bfs_edges


def unwrap_molecule_coords(
    coords_nm: NDArray[np.floating],
    bond_idxs: NDArray[np.int32],
    box_nm: Optional[NDArray[np.floating]],
) -> NDArray[np.float64]:
    """Make a molecule whole across an orthorhombic periodic box via BFS over its bond graph.

    Parameters
    ----------
    coords_nm:
        ``(M, 3)`` or ``(B, M, 3)`` coordinates in nm.
    bond_idxs:
        ``(n_bonds, 2)`` covalent bond index pairs in ``0..M-1``.
    box_nm:
        ``(3, 3)`` or ``(B, 3, 3)`` orthorhombic box vectors in nm, or ``None`` for vacuum.

    Returns
    -------
    NDArray[np.float64]
        Unwrapped coordinates with the same shape as ``coords_nm``.
    """
    arr = np.asarray(coords_nm, dtype=np.float64)
    if box_nm is None or bond_idxs.size == 0:
        return arr.copy()

    single = arr.ndim == 2
    if single:
        arr = arr[None, :, :]
        boxes = np.asarray(box_nm, dtype=np.float64)[None, :, :]
    else:
        boxes = np.asarray(box_nm, dtype=np.float64)
        if boxes.ndim == 2:
            boxes = np.broadcast_to(boxes[None, :, :], (arr.shape[0], 3, 3))

    n_atoms = arr.shape[1]
    bfs_edges = _compute_bfs_edges(n_atoms, bond_idxs)

    out = arr.copy()
    box_diags = np.diagonal(boxes, axis1=1, axis2=2)  # (B, 3)
    for parent, child in bfs_edges:
        delta = out[:, child, :] - out[:, parent, :]
        shift = np.round(delta / box_diags) * box_diags
        out[:, child, :] -= shift

    return out[0] if single else out


def get_endstate_real_atom_idxs(
    mol_a: Chem.Mol,
    mol_b: Chem.Mol,
    core: NDArray[np.int32],
    lamb: float,
    ligand_idxs: NDArray[np.int32],
) -> tuple[Chem.Mol, NDArray[np.int32]]:
    """Map a ``SingleTopology`` end-state (``lamb == 0`` or ``lamb == 1``) to its real atoms.

    Strips dummy atoms (``MOL_B`` at ``lamb == 0``, ``MOL_A`` at ``lamb == 1``) and
    returns ``(real_mol, real_atom_idxs_in_full_system)`` ordered to match the RDKit
    atom ordering of ``real_mol``.
    """
    from tmd.fe.single_topology import AtomMapMixin

    am = AtomMapMixin(mol_a, mol_b, np.asarray(core, dtype=np.int32))
    lig_idxs = np.asarray(ligand_idxs, dtype=np.int32)
    if np.isclose(lamb, 0.0):
        return mol_a, np.ascontiguousarray(lig_idxs[am.a_to_c], dtype=np.int32)
    elif np.isclose(lamb, 1.0):
        return mol_b, np.ascontiguousarray(lig_idxs[am.b_to_c], dtype=np.int32)
    else:
        raise ValueError(f"End-state reweighting requires lamb == 0.0 or 1.0, got {lamb}")


@runtime_checkable
class MLPotentialBackend(Protocol):
    """Protocol implemented by PyTorch / HyFF energy & force backends."""

    def energy_and_forces_ev(
        self,
        positions_angstrom: Any,
        atomic_numbers: Any,
        total_charge: int,
        multiplicity: int,
        compute_forces: bool = True,
    ) -> tuple[Any, Optional[Any]]:
        """Evaluate energies (eV) and optionally forces (eV/Angstrom, ``-dE/dx``).

        Parameters
        ----------
        positions_angstrom:
            ``torch.Tensor`` of shape ``(B, M, 3)`` in Angstroms.
        atomic_numbers:
            ``torch.Tensor`` of shape ``(M,)`` int64 atomic numbers.
        total_charge:
            Net molecular charge.
        multiplicity:
            Spin multiplicity ``2S + 1``.
        compute_forces:
            Whether forces ``(B, M, 3)`` in eV/Angstrom are requested.

        Returns
        -------
        energies_ev:
            ``torch.Tensor`` of shape ``(B,)`` in eV.
        forces_ev_per_angstrom:
            ``torch.Tensor`` of shape ``(B, M, 3)`` in eV/Angstrom (``-dE/dx``),
            or ``None`` if ``compute_forces=False``.
        """
        ...


class TorchCallableBackend:
    """Wrap any differentiable PyTorch function ``fn(pos_ang, z, charge, mult) -> E_ev``."""

    def __init__(self, energy_ev_fn: Callable[[Any, Any, int, int], Any]):
        self.energy_ev_fn = energy_ev_fn

    def energy_and_forces_ev(
        self,
        positions_angstrom: Any,
        atomic_numbers: Any,
        total_charge: int,
        multiplicity: int,
        compute_forces: bool = True,
    ) -> tuple[Any, Optional[Any]]:
        torch = _import_torch()
        if not compute_forces:
            with torch.no_grad():
                e_ev = self.energy_ev_fn(positions_angstrom, atomic_numbers, total_charge, multiplicity)
            return e_ev.reshape(-1), None

        with torch.enable_grad():
            pos = positions_angstrom.detach().requires_grad_(True)
            e_ev = self.energy_ev_fn(pos, atomic_numbers, total_charge, multiplicity).reshape(-1)
            (grad_pos,) = torch.autograd.grad(e_ev.sum(), (pos,), create_graph=False, retain_graph=False)
        forces_ev_per_ang = -grad_pos
        return e_ev.detach(), forces_ev_per_ang.detach()


class HyFFBackend:
    """Adapter around Tencent-Hunyuan's ``hyff`` v1.5 package (``Tencent-Hunyuan/Hyra-results``).

    Supports OMol25 molecular models (``"mol-flash"``, ``"mol-pro"``, ``"presto"``,
    ``"vivace"``, ``"moderato"``, ``"andante"``, ``"largo"``) or a local checkpoint path.

    Execution paths:
      * **Single-structure CUDA MD / NEQ (``batches == 1`` with ``use_fast_engine=True``):**
        Caches a compiled ``hyff.Engine`` per ``(atomic_numbers, charge, multiplicity)``
        and calls ``engine.eval_gpu(pos_cuda_f32)`` with zero CPU roundtrips.
      * **Batched evaluation (``batches > 1``) or ``use_fast_engine=False``:**
        Evaluates ``model._potential.model`` directly on GPU/CPU tensors via
        ``hyff.graph.radius_edges`` + ``model.energy(...)`` (no autograd for energy-only)
        or ``hyff.graph.energy_forces(...)``.
    """

    def __init__(
        self,
        model_name: str = "mol-flash",
        device: Optional[str] = None,
        engine: str = "auto",
        dtype: str = "float32",
        long_range: Optional[str] = None,
    ):
        torch = _import_torch()
        self.model_name = model_name
        self.engine_mode = engine
        self.long_range = long_range
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        # HyFF v1.5 compiles per-atom-count graphs with torch.compile(fullgraph=True);
        # raise Dynamo's default cache_size_limit (8) so multi-ligand RBFE graphs don't hit FailOnRecompileLimitHit.
        if hasattr(torch, "_dynamo"):
            torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 128)
            if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
                torch._dynamo.config.accumulated_cache_size_limit = max(
                    int(torch._dynamo.config.accumulated_cache_size_limit), 512
                )
        self._hyff = self._import_hyff()
        load_kwargs: dict[str, Any] = {"device": str(self.device)}
        if long_range is not None:
            load_kwargs["long_range"] = long_range
        self._model = self._hyff.load(self.model_name, **load_kwargs)
        self._nn_model = self._model._potential.model
        self._nn_model.eval()
        self._cutoff = float(self._model.cutoff)
        self._fast_engines: dict[tuple[tuple[int, ...], int, int], Any] = {}
        self._fast_engine_disabled: bool = False

    @staticmethod
    def _import_hyff():
        try:
            import hyff
        except ImportError as exc:
            raise ImportError(
                "The `hyff` package is not installed. Install HyFF from "
                "https://github.com/Tencent-Hunyuan/Hyra-results (AI4Science/hyff) "
                "or pass a custom MLPotentialBackend (e.g. TorchCallableBackend)."
            ) from exc
        return hyff

    @staticmethod
    def _orient_for_cell_list(pos_np: NDArray[np.float32], min_span: float) -> NDArray[np.float32]:
        """Rotate coordinates so the principal axis aligns with (1, 1, 1) if any axis span < min_span.

        Works around an upstream nvalchemiops cell-list bug where a flat molecule
        lying near a coordinate plane yields ``floor(cell_len / cutoff) == 0``.
        Used only to initialize ``create_engine``; runtime ``eval_gpu`` evaluates
        the true unrotated coordinates.
        """
        if pos_np.shape[0] < 2 or float(np.ptp(pos_np, axis=0).min()) >= min_span:
            return pos_np
        centered = pos_np.astype(np.float64) - np.mean(pos_np, axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=True)
        # Map principal axis (vt[0]) onto (1, 1, 1)/sqrt(3) with an orthonormal right-handed basis
        u0 = np.array([1.0, 1.0, 1.0], dtype=np.float64) / np.sqrt(3.0)
        u1 = np.array([1.0, -1.0, 0.0], dtype=np.float64) / np.sqrt(2.0)
        u2 = np.cross(u0, u1)
        target_basis = np.stack([u0, u1, u2], axis=1)  # (3, 3)
        rot = vt.T @ target_basis.T
        if np.linalg.det(rot) < 0:
            target_basis[:, 2] *= -1.0
            rot = vt.T @ target_basis.T
        rot_pos = (centered @ rot).astype(np.float32)
        # Ensure every axis exceeds min_span for nvalchemiops cell-list allocation
        for ax in range(3):
            span = float(np.ptp(rot_pos[:, ax]))
            if span < min_span:
                center_ax = float(np.mean(rot_pos[:, ax]))
                if span > 1e-3:
                    rot_pos[:, ax] = center_ax + (rot_pos[:, ax] - center_ax) * (min_span / span)
                else:
                    rot_pos[:, ax] = np.linspace(-0.5 * min_span, 0.5 * min_span, rot_pos.shape[0], dtype=np.float32)
        return rot_pos

    def _get_fast_engine(self, pos_ang_single: Any, z_t: Any, total_charge: int, multiplicity: int) -> Any:
        if self._fast_engine_disabled:
            return None
        z_key = tuple(int(v) for v in z_t.detach().cpu().tolist())
        key = (z_key, int(total_charge), int(multiplicity))
        if key in self._fast_engines:
            return self._fast_engines[key]
        # Cap cached CUDA-graphed engines to keep VRAM bounded across large RBFE graphs
        if len(self._fast_engines) >= 4:
            oldest_key = next(iter(self._fast_engines))
            old_eng = self._fast_engines.pop(oldest_key)
            if old_eng is not None and hasattr(old_eng, "close"):
                old_eng.close()
        pos_np = pos_ang_single.detach().cpu().numpy().astype(np.float32)
        init_pos = self._orient_for_cell_list(pos_np, float(getattr(self, "_cutoff", 6.0)) + 3.0)
        z_np = np.asarray(z_key, dtype=np.int64)
        torch = _import_torch()
        # Run create_engine on the default CUDA stream with explicit synchronization:
        # hyff's nvalchemiops/Warp kernels execute on stream 0 and would race with
        # tensors allocated on TMD's non-default Context CUDA stream.
        use_def_stream = self.device.type == "cuda"
        if use_def_stream:
            torch.cuda.synchronize(self.device)
        stream_ctx = (
            torch.cuda.stream(torch.cuda.default_stream(self.device)) if use_def_stream else contextlib.nullcontext()
        )
        try:
            with stream_ctx:
                eng = self._model.create_engine(
                    init_pos, z_np, cell=None, charge=total_charge, multiplicity=multiplicity
                )
            if use_def_stream:
                torch.cuda.synchronize(self.device)
        except IndexError as exc:
            # Compact molecules whose total diameter < cutoff + skin hit nvalchemiops
            # cell-list zero-bin IndexError; fall back cleanly to eager GPU evaluation.
            warnings.warn(
                f"HyFF fast compiled engine cell-list initialization failed for {self.model_name!r} "
                f"({exc}); falling back to eager GPU evaluation for this ligand.",
                RuntimeWarning,
            )
            self._fast_engines[key] = None
            return None
        except RuntimeError as exc:
            # HyFF v1.5 Gen-1 models (presto..largo) cap compiled engines at 2 per process
            # via CompiledEngineProcessLimitError; fall back cleanly to the GPU eager model.
            if "compiled engine construction refused" in str(exc).lower() or (
                type(exc).__name__ == "CompiledEngineProcessLimitError"
            ):
                warnings.warn(
                    f"HyFF compiled-engine per-process limit reached for {self.model_name!r}; "
                    "falling back to eager GPU model evaluation for remaining ligands.",
                    RuntimeWarning,
                )
                self._fast_engine_disabled = True
                return None
            raise
        self._fast_engines[key] = eng
        return eng

    def close(self) -> None:
        for eng in self._fast_engines.values():
            if eng is not None and hasattr(eng, "close"):
                eng.close()
        self._fast_engines.clear()

    def energy_and_forces_ev(
        self,
        positions_angstrom: Any,
        atomic_numbers: Any,
        total_charge: int,
        multiplicity: int,
        compute_forces: bool = True,
    ) -> tuple[Any, Optional[Any]]:
        torch = _import_torch()
        from hyff.graph import energy_forces as hyff_energy_forces
        from hyff.graph import radius_edges

        pos = positions_angstrom.to(device=self.device, dtype=torch.float32)
        z = atomic_numbers.to(device=self.device, dtype=torch.int64)
        batches, n_atoms, _ = pos.shape

        # Fast zero-CPU-roundtrip path for single-molecule CUDA force evaluation (NEQ MD steps).
        # Skip compiled-engine creation for energy-only calls so Gen-1 models don't exhaust their
        # per-process compiled-engine budget during Stage 2 reweighting.
        if (
            batches == 1
            and compute_forces
            and self.device.type == "cuda"
            and self.engine_mode != "eager"
            and not self._fast_engine_disabled
        ):
            eng = self._get_fast_engine(pos[0], z, total_charge, multiplicity)
            if eng is not None:
                try:
                    cur_stream = torch.cuda.current_stream(self.device)
                    def_stream = torch.cuda.default_stream(self.device)
                    if cur_stream != def_stream:
                        def_stream.wait_stream(cur_stream)
                        with torch.cuda.stream(def_stream):
                            e_gpu, f_gpu, _ = eng.eval_gpu(pos[0])
                        cur_stream.wait_stream(def_stream)
                    else:
                        e_gpu, f_gpu, _ = eng.eval_gpu(pos[0])
                    energies = e_gpu.to(device=positions_angstrom.device, dtype=torch.float64).reshape(1)
                    forces = f_gpu.to(device=positions_angstrom.device, dtype=positions_angstrom.dtype).reshape(
                        1, n_atoms, 3
                    )
                    return energies, forces
                except IndexError:
                    # Fall back to dense eager evaluation if a flat conformer triggers a cell-list
                    # rebuild with a zero-width axis during MD.
                    pass

        # Batched GPU/CPU path (zero CPU roundtrips for both energy-only and forces)
        flat_pos = pos.reshape(batches * n_atoms, 3)
        flat_z = z.unsqueeze(0).expand(batches, n_atoms).reshape(batches * n_atoms)
        batch_idx = torch.repeat_interleave(torch.arange(batches, device=self.device, dtype=torch.int64), n_atoms)
        ptr = torch.arange(0, (batches + 1) * n_atoms, n_atoms, device=self.device, dtype=torch.int64)
        batch = {
            "positions": flat_pos,
            "atomic_numbers": flat_z,
            "batch": batch_idx,
            "ptr": ptr,
            "n_atoms": torch.full((batches,), float(n_atoms), device=self.device, dtype=torch.float32),
            "total_charge": torch.full((batches,), float(total_charge), device=self.device, dtype=torch.float32),
            "multiplicity": torch.full((batches,), int(multiplicity), device=self.device, dtype=torch.int64),
        }
        edges = radius_edges(batch, self._cutoff)

        if compute_forces:
            e_t, f_t = hyff_energy_forces(self._nn_model, batch, edges)
            energies = e_t.detach().to(device=positions_angstrom.device, dtype=torch.float64).reshape(batches)
            forces = (
                f_t.detach()
                .to(device=positions_angstrom.device, dtype=positions_angstrom.dtype)
                .reshape(batches, n_atoms, 3)
            )
            return energies, forces

        with torch.no_grad():
            e_t = self._nn_model.energy(batch, edges)
        energies = e_t.detach().to(device=positions_angstrom.device, dtype=torch.float64).reshape(batches)
        return energies, None


class HyFFEnergyModel:
    """High-level wrapper pairing an :class:`MLPotentialBackend` with unit conversions,
    electronic-state handling, and reference energy offset subtraction.

    Subtracting a per-molecule constant ``energy_offset_kj`` keeps energies near
    ``O(0..100 kJ/mol)`` instead of ``-10^6 kJ/mol``, avoiding both float32
    catastrophic cancellation and ``__int128`` fixed-point overflow in TMD.
    Because ``energy_offset_kj`` is identical for a ligand in solvent and complex,
    it cancels identically in ``ddG = dG_complex - dG_solvent``.
    """

    def __init__(
        self,
        backend: MLPotentialBackend,
        name: str = "hyff",
        device: Optional[str] = None,
    ):
        self.backend = backend
        self.name = name
        self.device = device

    @classmethod
    def from_hyff(
        cls,
        model_name: str = "moderato",
        device: Optional[str] = None,
        engine: str = "auto",
        dtype: str = "float32",
        long_range: Optional[str] = None,
    ) -> "HyFFEnergyModel":
        backend = HyFFBackend(
            model_name=model_name,
            device=device,
            engine=engine,
            dtype=dtype,
            long_range=long_range,
        )
        return cls(backend=backend, name=f"hyff:{model_name}", device=device)

    @classmethod
    def from_torch_fn(
        cls,
        energy_ev_fn: Callable[[Any, Any, int, int], Any],
        name: str = "torch_ml",
        device: Optional[str] = None,
    ) -> "HyFFEnergyModel":
        return cls(backend=TorchCallableBackend(energy_ev_fn), name=name, device=device)

    def compute_reference_offset_kj(
        self,
        mol: Chem.Mol,
        ref_coords_nm: Optional[NDArray[np.floating]] = None,
        total_charge: Optional[int] = None,
        multiplicity: Optional[int] = None,
    ) -> float:
        """Compute a constant reference energy (kJ/mol) on ``ref_coords_nm`` (or RDKit conformer)."""
        if ref_coords_nm is None:
            conf = mol.GetConformer(0)
            # RDKit GetPositions() is in Angstroms -> convert to nm
            ref_coords_nm = np.asarray(conf.GetPositions(), dtype=np.float64) * ANGSTROM_TO_NM
        u_arr = self.evaluate_batch_kj(
            np.asarray(ref_coords_nm, dtype=np.float64)[None, :, :],
            mol,
            energy_offset_kj=0.0,
            total_charge=total_charge,
            multiplicity=multiplicity,
        )
        return float(u_arr[0])

    def evaluate_batch_kj(
        self,
        coords_nm: NDArray[np.floating],
        mol: Chem.Mol,
        batch_size: int = 64,
        energy_offset_kj: float = 0.0,
        total_charge: Optional[int] = None,
        multiplicity: Optional[int] = None,
    ) -> NDArray[np.float64]:
        """Evaluate shifted energies ``U_HyFF(x) - energy_offset_kj`` (kJ/mol) for ``(N_frames, M, 3)`` coords."""
        torch = _import_torch()
        arr = np.asarray(coords_nm, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        n_frames, n_atoms, _ = arr.shape
        z_np, q, mult = get_mol_electronic_state(mol, total_charge=total_charge, multiplicity=multiplicity)
        if n_atoms != len(z_np):
            raise ValueError(f"Coordinate atom count {n_atoms} != molecule atom count {len(z_np)}")

        dev = torch.device(self.device if self.device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        z_t = torch.as_tensor(z_np, dtype=torch.long, device=dev)

        energies_kj = np.empty(n_frames, dtype=np.float64)
        for start in range(0, n_frames, batch_size):
            end = min(start + batch_size, n_frames)
            pos_ang = torch.as_tensor(
                np.ascontiguousarray(arr[start:end] * NM_TO_ANGSTROM),
                dtype=torch.float64,
                device=dev,
            )
            e_ev, _ = self.backend.energy_and_forces_ev(
                pos_ang, z_t, total_charge=q, multiplicity=mult, compute_forces=False
            )
            energies_kj[start:end] = e_ev.detach().cpu().numpy().astype(np.float64) * EV_TO_KJ_MOL - energy_offset_kj

        return energies_kj

    def make_torch_potential(
        self,
        num_atoms: int,
        mol: Chem.Mol,
        atom_idxs: Optional[NDArray[np.int32]] = None,
        energy_offset_kj: float = 0.0,
        num_systems: int = 1,
        total_charge: Optional[int] = None,
        multiplicity: Optional[int] = None,
        unwrap_pbc: bool = False,
        step_observer_holder: Optional[dict[str, Any]] = None,
    ) -> TorchPotential:
        """Construct a :class:`TorchPotential` implementing ``params[0] * (U_HyFF(x_lig) - E_offset)``.

        When ``params`` is empty / ``None``, uses scale factor ``1.0``.
        When ``params`` has length 1 (``[lambda_ml]``):
          * ``u      = lambda_ml * (U_HyFF(x_lig) - energy_offset_kj)``
          * ``du_dx  = lambda_ml * (-forces_kj_per_nm)``
          * ``du_dp  = [sum_b (U_HyFF(x_lig_b) - energy_offset_kj)]``

        If ``unwrap_pbc=True``, checks covalent bond lengths against the orthorhombic
        box on each call and unwraps across periodic boundaries before evaluating HyFF
        (preserving exact gradients since integer box shifts have identity Jacobian).
        If ``step_observer_holder`` is supplied and contains a ``"callback"`` callable,
        ``_force_fn`` invokes ``callback(u_shifted, x_nm_unwrapped)`` so NEQ switching
        can accumulate exact protocol work without a duplicate HyFF evaluation.
        """
        torch = _import_torch()
        z_np, q, mult = get_mol_electronic_state(mol, total_charge=total_charge, multiplicity=multiplicity)
        if atom_idxs is not None and len(atom_idxs) != len(z_np):
            raise ValueError(f"len(atom_idxs)={len(atom_idxs)} != len(mol)={len(z_np)}")
        if atom_idxs is None and num_atoms != len(z_np):
            raise ValueError(f"num_atoms={num_atoms} != len(mol)={len(z_np)}")

        bfs_edges = _compute_bfs_edges(len(z_np), get_mol_bond_indices(mol)) if unwrap_pbc else []
        z_cache: dict[Any, Any] = {}
        bfs_cache: dict[Any, tuple[Any, Any]] = {}

        def _get_z(device: Any) -> Any:
            if device not in z_cache:
                z_cache[device] = torch.as_tensor(z_np, dtype=torch.long, device=device)
            return z_cache[device]

        def _maybe_unwrap_pbc(x_nm: Any, box_nm: Any) -> Any:
            if not bfs_edges or box_nm is None:
                return x_nm
            dev = x_nm.device
            if dev not in bfs_cache:
                parents = torch.tensor([e[0] for e in bfs_edges], dtype=torch.long, device=dev)
                children = torch.tensor([e[1] for e in bfs_edges], dtype=torch.long, device=dev)
                bfs_cache[dev] = (parents, children)
            parents_t, children_t = bfs_cache[dev]
            box_diag = torch.diagonal(box_nm.to(dtype=x_nm.dtype), dim1=-2, dim2=-1)  # (B, 3)
            # Fast single-kernel check: skip cloning/loop when all bonds are intact (normal MD case)
            deltas = x_nm[:, children_t, :] - x_nm[:, parents_t, :]
            if not bool((torch.abs(deltas) > 0.5 * box_diag[:, None, :]).any().item()):
                return x_nm
            x_out = x_nm.clone()
            for p_idx, c_idx in bfs_edges:
                d = x_out[:, c_idx, :] - x_out[:, p_idx, :]
                x_out[:, c_idx, :] = x_out[:, c_idx, :] - torch.round(d / box_diag) * box_diag
            return x_out

        def _scale_from_params(params: Optional[Any], x: Any) -> Any:
            batches = int(x.shape[0])
            if params is None or params.numel() == 0:
                return torch.ones((batches,), dtype=torch.float64, device=x.device)
            p_flat = params.to(dtype=torch.float64).reshape(-1)
            if p_flat.numel() == 1:
                return p_flat.expand(batches)
            if p_flat.numel() == batches:
                return p_flat
            raise ValueError(
                f"Expected 0, 1, or batches={batches} scale parameters for HyFF TorchPotential, got {p_flat.numel()}"
            )

        class _BackendEnergyFn(torch.autograd.Function):  # type: ignore[name-defined]
            @staticmethod
            def forward(ctx: Any, pos_ang: Any, z_t: Any) -> Any:
                need_forces = bool(pos_ang.requires_grad)
                e_ev, forces_ev_ang = self.backend.energy_and_forces_ev(
                    pos_ang.detach(),
                    z_t,
                    total_charge=q,
                    multiplicity=mult,
                    compute_forces=need_forces,
                )
                ctx.save_for_backward(forces_ev_ang)
                return e_ev.to(dtype=torch.float64)

            @staticmethod
            def backward(ctx: Any, grad_output: Any) -> tuple[Any, None]:
                (forces_ev_ang,) = ctx.saved_tensors
                if forces_ev_ang is None:
                    return None, None
                # forces_ev_ang = -dE/d(pos_ang)
                grad_pos = -forces_ev_ang * grad_output.to(dtype=forces_ev_ang.dtype).reshape(-1, 1, 1)
                return grad_pos, None

        def _energy_fn(x_nm: Any, params: Optional[Any], box_nm: Any) -> Any:
            scale = _scale_from_params(params, x_nm)
            x_eval = _maybe_unwrap_pbc(x_nm, box_nm)
            pos_ang = x_eval * NM_TO_ANGSTROM
            z_t = _get_z(x_eval.device)
            e_ev = _BackendEnergyFn.apply(pos_ang, z_t)
            u_shifted = e_ev * EV_TO_KJ_MOL - float(energy_offset_kj)
            return scale * u_shifted

        def _force_fn(x_nm: Any, params: Optional[Any], box_nm: Any) -> tuple[Any, Any]:
            scale = _scale_from_params(params, x_nm)
            x_eval = _maybe_unwrap_pbc(x_nm, box_nm)
            pos_ang = x_eval * NM_TO_ANGSTROM
            z_t = _get_z(x_eval.device)
            e_ev, forces_ev_ang = self.backend.energy_and_forces_ev(
                pos_ang, z_t, total_charge=q, multiplicity=mult, compute_forces=True
            )
            assert forces_ev_ang is not None
            u_shifted = e_ev.to(dtype=torch.float64) * EV_TO_KJ_MOL - float(energy_offset_kj)
            if step_observer_holder is not None:
                obs = step_observer_holder.get("callback")
                if obs is not None:
                    obs(u_shifted, x_eval)
            du_dx_kj_nm = (-forces_ev_ang.to(dtype=x_nm.dtype)) * EV_PER_ANGSTROM_TO_KJ_MOL_PER_NM
            return scale * u_shifted, scale.to(dtype=x_nm.dtype).reshape(-1, 1, 1) * du_dx_kj_nm

        return TorchPotential(
            num_atoms=num_atoms,
            energy_fn=_energy_fn,
            atom_idxs=atom_idxs,
            num_systems=num_systems,
            force_fn=_force_fn,
        )


def scale_mm_intramolecular_params(
    pot: Any,
    base_params: NDArray[np.floating],
    scale: float,
) -> NDArray[np.float64]:
    """Scale the energy-linear force constants/charges/epsilons of a ligand intramolecular MM potential.

    Works for:
      * ``HarmonicBond`` (``params[:, 0] = k``)
      * ``HarmonicAngle`` (``params[:, 0] = k``)
      * ``PeriodicTorsion`` (``params[:, 0] = k``)
      * ``NonbondedPairListPrecomputed`` (``params[:, 0] = q_ij``, ``params[:, 2] = eps_ij``)
    """
    from tmd.potentials import HarmonicAngle, HarmonicBond, NonbondedPairListPrecomputed, PeriodicTorsion

    p = np.array(base_params, dtype=np.float64, copy=True)
    if p.size == 0:
        return p
    if isinstance(pot, (HarmonicBond, HarmonicAngle, PeriodicTorsion)):
        p[:, 0] *= scale
    elif isinstance(pot, NonbondedPairListPrecomputed):
        p[:, 0] *= scale
        p[:, 2] *= scale
    else:
        raise TypeError(f"Unsupported intramolecular MM potential type for scaling: {type(pot)}")
    return p


@dataclass
class EndpointMLMMSystem:
    """Container for a dummy-atom-free ML/MM mechanical-embedding endpoint system.

    Keeps host/environment potentials completely separate from the ligand's
    intramolecular MM potentials and HyFF :class:`TorchPotential`, enabling
    fast on-device parameter updates during NEQ switching without touching
    host buffers.
    """

    mol: Chem.Mol
    num_atoms: int
    ligand_idxs: NDArray[np.int32]
    masses: NDArray[np.float64]
    host_potentials: list[BoundPotential]
    ligand_mm_potentials: list[BoundPotential]
    ligand_mm_base_params: list[NDArray[np.float64]]
    hyff_potential: TorchPotential
    energy_offset_kj: float
    bond_idxs_for_unwrapping: NDArray[np.int32]
    ligand_only_mm_potentials: list[BoundPotential]
    ligand_only_hyff_potential: TorchPotential
    hyff_step_observer: dict[str, Any] = field(default_factory=dict)

    def get_potentials_at_lambda(self, lam_ml: float) -> list[BoundPotential]:
        """Return full system ``BoundPotential`` list at ML coupling ``lam_ml in [0, 1]``."""
        mm_scale = 1.0 - float(lam_ml)
        scaled_lig_mm = [
            bp.potential.bind(scale_mm_intramolecular_params(bp.potential, base_p, mm_scale))
            for bp, base_p in zip(self.ligand_mm_potentials, self.ligand_mm_base_params)
        ]
        hyff_bp = self.hyff_potential.bind(np.array([float(lam_ml)], dtype=np.float64))
        return list(self.host_potentials) + scaled_lig_mm + [hyff_bp]


def build_ligand_intramolecular_mm_potentials(
    mol: Chem.Mol,
    ff: Any,
    num_atoms: Optional[int] = None,
    atom_offset: int = 0,
) -> list[BoundPotential]:
    """Build exact standalone intramolecular MM ``BoundPotential``s for ``mol``.

    Matches ``SingleTopology.setup_end_state`` (bond, angle, proper, improper,
    and ``nonbonded_pair_list`` with ``intramol_params=True``).
    """
    from tmd.fe import topology
    from tmd.potentials import HarmonicAngle, HarmonicBond, NonbondedPairListPrecomputed, PeriodicTorsion

    top = topology.BaseTopology(mol, ff)
    n_total = mol.GetNumAtoms() if num_atoms is None else int(num_atoms)

    def _shift(idxs: NDArray) -> NDArray[np.int32]:
        arr = np.asarray(idxs, dtype=np.int32)
        return arr + atom_offset if arr.size > 0 else arr

    bps: list[BoundPotential] = []

    hb_params, hb_pot = top.parameterize_harmonic_bond(ff.hb_handle.params)
    bps.append(HarmonicBond(n_total, _shift(hb_pot.idxs)).bind(np.asarray(hb_params, dtype=np.float64)))

    ha_params, ha_pot = top.parameterize_harmonic_angle(ff.ha_handle.params)
    bps.append(HarmonicAngle(n_total, _shift(ha_pot.idxs)).bind(np.asarray(ha_params, dtype=np.float64)))

    pt_params, pt_pot = top.parameterize_proper_torsion(ff.pt_handle.params)
    bps.append(PeriodicTorsion(n_total, _shift(pt_pot.idxs)).bind(np.asarray(pt_params, dtype=np.float64)))

    it_params, it_pot = top.parameterize_improper_torsion(ff.it_handle.params)
    bps.append(PeriodicTorsion(n_total, _shift(it_pot.idxs)).bind(np.asarray(it_params, dtype=np.float64)))

    nbpl_params, nbpl_pot = top.parameterize_nonbonded_pairlist(
        ff.q_handle.params,
        ff.q_handle_intra.params,
        ff.lj_handle.params,
        ff.lj_handle_intra.params,
        intramol_params=True,
    )
    bps.append(
        NonbondedPairListPrecomputed(n_total, _shift(nbpl_pot.idxs), nbpl_pot.cutoff).bind(
            np.asarray(nbpl_params, dtype=np.float64)
        )
    )
    return bps


def build_endpoint_mlmm_system(
    mol: Chem.Mol,
    ff: Any,
    hyff_model: HyFFEnergyModel,
    host_config: Optional[Any] = None,
    energy_offset_kj: Optional[float] = None,
    use_hmr: bool = True,
    num_systems: int = 1,
    include_chiral_restraints: bool = True,
) -> EndpointMLMMSystem:
    """Build a dummy-atom-free mechanical-embedding ML/MM endpoint system.

    Parameters
    ----------
    mol:
        RDKit molecule (with 3D conformer) at the end-state.
    ff:
        TMD :class:`~tmd.ff.Forcefield`.
    hyff_model:
        :class:`HyFFEnergyModel` providing HyFF (or PyTorch ML) energies and forces.
    host_config:
        Optional :class:`~tmd.md.builders.HostConfig` (solvent or protein+water).
        If ``None``, constructs a vacuum ligand system.
    energy_offset_kj:
        Constant energy offset subtracted from HyFF energies. If ``None``,
        calibrated automatically on ``mol``'s reference conformer.
    use_hmr:
        Whether to apply Hydrogen Mass Repartitioning (default ``True``; masses
        cancel identically in classical configurational free energies while
        reducing X-H shadow-work discretization error by 3-4x).
    num_systems:
        Number of batched replicas (default ``1``).
    include_chiral_restraints:
        Whether to include ``ChiralAtomRestraint`` (matching
        ``SingleTopology.setup_intermediate_state``; ``ChiralBondRestraint`` is
        intentionally disabled in production TMD RBFE) as a lambda-independent
        stereochemical guard.
    """
    from tmd.constants import DEFAULT_CHIRAL_ATOM_RESTRAINT_K, DEFAULT_CHIRAL_BOND_RESTRAINT_K
    from tmd.fe import model_utils, topology
    from tmd.fe.utils import get_mol_masses
    from tmd.potentials import (
        ChiralAtomRestraint,
        FlatBottomRestraint,
        HarmonicAngle,
        HarmonicBond,
        PeriodicTorsion,
    )

    if energy_offset_kj is None:
        energy_offset_kj = hyff_model.compute_reference_offset_kj(mol)

    n_lig = mol.GetNumAtoms()
    lig_masses = np.asarray(get_mol_masses(mol), dtype=np.float64)
    bond_idxs = get_mol_bond_indices(mol)
    top = topology.BaseTopology(mol, ff)

    if host_config is None:
        n_host = 0
        num_atoms = n_lig
        ligand_idxs = np.arange(n_lig, dtype=np.int32)
        host_potentials: list[BoundPotential] = []
        ligand_mm_potentials = build_ligand_intramolecular_mm_potentials(mol, ff, num_atoms=num_atoms, atom_offset=0)
        if use_hmr and bond_idxs.size > 0:
            lig_masses = np.asarray(model_utils.apply_hmr(lig_masses, bond_idxs), dtype=np.float64)
        masses = lig_masses
    else:
        n_host = int(len(host_config.masses))
        num_atoms = n_host + n_lig
        ligand_idxs = np.arange(n_host, num_atoms, dtype=np.int32)

        # Build host-only bonded + host-host/host-guest nonbonded (with all guest-guest excluded)
        hs = host_config.host_system
        hgt = topology.HostGuestTopology(hs.get_U_fns(), top, host_config.num_water_atoms, ff, host_config.omm_topology)
        ff_params = ff.get_params()
        nb_params, nb_pot = hgt.parameterize_nonbonded(
            ff_params.q_params,
            ff_params.q_params_intra,
            ff_params.lj_params,
            ff_params.lj_params_intra,
            lamb=0.0,
        )

        host_potentials = [
            HarmonicBond(num_atoms, np.asarray(hs.bond.potential.idxs, dtype=np.int32)).bind(
                np.asarray(hs.bond.params, dtype=np.float64)
            ),
            HarmonicAngle(num_atoms, np.asarray(hs.angle.potential.idxs, dtype=np.int32)).bind(
                np.asarray(hs.angle.params, dtype=np.float64)
            ),
            PeriodicTorsion(num_atoms, np.asarray(hs.proper.potential.idxs, dtype=np.int32)).bind(
                np.asarray(hs.proper.params, dtype=np.float64)
            ),
            PeriodicTorsion(num_atoms, np.asarray(hs.improper.potential.idxs, dtype=np.int32)).bind(
                np.asarray(hs.improper.params, dtype=np.float64)
            ),
            nb_pot.bind(np.asarray(nb_params, dtype=np.float64)),
            FlatBottomRestraint(
                num_atoms,
                np.asarray(hs.positional_restraint.potential.idxs, dtype=np.int32),
                np.asarray(hs.positional_restraint.potential.restraint_coords, dtype=np.float64),
            ).bind(np.asarray(hs.positional_restraint.params, dtype=np.float64)),
        ]

        ligand_mm_potentials = build_ligand_intramolecular_mm_potentials(
            mol, ff, num_atoms=num_atoms, atom_offset=n_host
        )

        host_masses = np.asarray(host_config.masses, dtype=np.float64)
        if use_hmr:
            host_masses = np.asarray(model_utils.apply_hmr(host_masses, hs.bond.potential.idxs), dtype=np.float64)
            if bond_idxs.size > 0:
                lig_masses = np.asarray(model_utils.apply_hmr(lig_masses, bond_idxs), dtype=np.float64)
        masses = np.concatenate([host_masses, lig_masses])

    if include_chiral_restraints and mol.GetNumConformers() > 0:
        # Match SingleTopology.setup_intermediate_state: include ChiralAtomRestraint only
        # (ChiralBondRestraint is intentionally disabled in production TMD RBFE).
        chiral_atom_bp, _ = top.setup_chiral_restraints(
            DEFAULT_CHIRAL_ATOM_RESTRAINT_K, DEFAULT_CHIRAL_BOND_RESTRAINT_K
        )
        ca_idxs = np.asarray(chiral_atom_bp.potential.idxs, dtype=np.int32)
        if ca_idxs.size > 0:
            host_potentials.append(
                ChiralAtomRestraint(num_atoms, ca_idxs + n_host).bind(
                    np.asarray(chiral_atom_bp.params, dtype=np.float64)
                )
            )

    step_observer_holder: dict[str, Any] = {}
    hyff_pot = hyff_model.make_torch_potential(
        num_atoms=num_atoms,
        mol=mol,
        atom_idxs=ligand_idxs,
        energy_offset_kj=energy_offset_kj,
        num_systems=num_systems,
        unwrap_pbc=(host_config is not None),
        step_observer_holder=step_observer_holder,
    )
    ligand_only_mm_potentials = (
        ligand_mm_potentials
        if host_config is None
        else build_ligand_intramolecular_mm_potentials(mol, ff, num_atoms=n_lig, atom_offset=0)
    )
    ligand_only_hyff_pot = hyff_model.make_torch_potential(
        num_atoms=n_lig,
        mol=mol,
        atom_idxs=None,
        energy_offset_kj=energy_offset_kj,
        num_systems=1,
    )

    return EndpointMLMMSystem(
        mol=mol,
        num_atoms=num_atoms,
        ligand_idxs=ligand_idxs,
        masses=masses,
        host_potentials=host_potentials,
        ligand_mm_potentials=ligand_mm_potentials,
        ligand_mm_base_params=[np.asarray(bp.params, dtype=np.float64).copy() for bp in ligand_mm_potentials],
        hyff_potential=hyff_pot,
        energy_offset_kj=float(energy_offset_kj),
        bond_idxs_for_unwrapping=bond_idxs,
        ligand_only_mm_potentials=ligand_only_mm_potentials,
        ligand_only_hyff_potential=ligand_only_hyff_pot,
        hyff_step_observer=step_observer_holder,
    )
