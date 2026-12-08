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

"""Classical FEP + HyFF End-State Reweighting (Tier 1A and Tier 1B).

Provides:
  * **Tier 1A (Direct Reweighting):** Single-step exponential (Zwanzig)
    reweighting on saved end-state trajectories (``lambda0_traj.npz`` /
    ``lambda1_traj.npz``) with Kish Effective Sample Size (ESS), Pareto-Smoothed
    Importance Sampling tail index (``psis_k``), and bootstrap uncertainty.
  * **Tier 1B (Nonequilibrium Switching & Crooks BAR):** Unidirectional
    Jarzynski and bidirectional Crooks BAR nonequilibrium switching driven
    directly by TMD's GPU ``Context`` + ``DLPackPotential`` (with an exact
    BAOAB Langevin CPU fallback for testing without CUDA), plus a **two-stage**
    ``MM --(NEQ)--> fast HyFF --(single-step)--> accurate HyFF`` estimator.
  * **RBFE Cycle Combination:** Combines solvent and complex endpoint
    corrections with exact cancellation of per-molecule reference offsets.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.stats import genpareto

from tmd.constants import BOLTZ, DEFAULT_PRESSURE, DEFAULT_TEMP, KCAL_TO_KJ
from tmd.fe.hyff import (
    EndpointMLMMSystem,
    HyFFEnergyModel,
    build_endpoint_mlmm_system,
    build_ligand_intramolecular_mm_potentials,
    get_mol_bond_indices,
    scale_mm_intramolecular_params,
    unwrap_molecule_coords,
)


def _has_cuda_custom_ops() -> bool:
    """Return True if compiled CUDA custom_ops (with DLPackPotential) is available."""
    try:
        from tmd.lib import custom_ops

        # Stub classes in custom_ops.py have no C++ __init__ taking 4 args;
        # compiled pybind11 modules define __file__ ending in .so / .pyd
        mod_file = getattr(custom_ops, "__file__", "") or ""
        return mod_file.endswith((".so", ".pyd")) and hasattr(custom_ops, "DLPackPotential_f32")
    except Exception:
        return False


def one_sided_exp_np(delta_u: NDArray[np.floating]) -> float:
    """Numerically stable exponential averaging (Zwanzig / Jarzynski) in float64.

    Computes ``-log(mean(exp(-delta_u)))`` where ``delta_u = beta * (U_1 - U_0)``
    or dimensionless reduced work ``beta * W``.
    """
    arr = np.asarray(delta_u, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("delta_u must be non-empty")
    return float(-(logsumexp(-arr) - np.log(arr.size)))


def solve_bar_np(w_fwd: NDArray[np.floating], w_rev: NDArray[np.floating]) -> tuple[float, float]:
    """Solve Bennett Acceptance Ratio (BAR) for dimensionless ``df`` and asymptotic stderr.

    Parameters
    ----------
    w_fwd:
        Forward reduced works ``beta * W_{0->1}`` (shape ``(N_F,)``).
    w_rev:
        Reverse reduced works ``beta * W_{1->0}`` (shape ``(N_R,)``).

    Returns
    -------
    df : float
        Dimensionless free energy difference ``beta * (F_1 - F_0)``.
    df_err : float
        Asymptotic standard error of ``df`` (Shirts et al. 2003).
    """
    wf = np.asarray(w_fwd, dtype=np.float64).reshape(-1)
    wr = np.asarray(w_rev, dtype=np.float64).reshape(-1)
    n_f = float(wf.size)
    n_r = float(wr.size)
    if n_f == 0 or n_r == 0:
        raise ValueError("Both forward and reverse work arrays must be non-empty")

    log_m = np.log(n_f / n_r)

    def _log_fermi(x: NDArray[np.float64]) -> NDArray[np.float64]:
        # -log(1 + exp(x)) stably
        return -np.logaddexp(0.0, x)

    def _bar_zero(c: float) -> float:
        log_lhs = float(logsumexp(_log_fermi(log_m + wf - c)))
        log_rhs = float(logsumexp(_log_fermi(-(log_m - wr - c))))
        return log_lhs - log_rhs

    # Bracket root robustly using the forward/reverse EXP bounds
    f_fwd = one_sided_exp_np(wf)
    f_rev = -one_sided_exp_np(wr)
    lo = min(f_fwd, f_rev) - 5.0
    hi = max(f_fwd, f_rev) + 5.0
    for _ in range(30):
        if _bar_zero(lo) * _bar_zero(hi) <= 0.0:
            break
        span = hi - lo
        lo -= span
        hi += span

    df = float(brentq(_bar_zero, lo, hi, xtol=1e-10, rtol=1e-10, maxiter=200))

    # Asymptotic variance: Shirts, Bair, Hooker, Pande (PRL 2003)
    # var(df) = (1 / <f(x) * f(-x)>) - (N_F + N_R)/(N_F * N_R)
    x_f = log_m + wf - df
    x_r = -(log_m - wr - df)
    # f(x) * (1 - f(x)) = exp(-logaddexp(0, x) - logaddexp(0, -x))
    log_prod_f = _log_fermi(x_f) + _log_fermi(-x_f)
    log_prod_r = _log_fermi(x_r) + _log_fermi(-x_r)
    denom = float(np.sum(np.exp(log_prod_f)) + np.sum(np.exp(log_prod_r)))
    if denom <= 0.0:
        return df, float("nan")
    var = (1.0 / denom) - (n_f + n_r) / (n_f * n_r)
    df_err = float(np.sqrt(max(var, 0.0)))
    return df, df_err


def compute_kish_ess(delta_u: NDArray[np.floating]) -> float:
    """Compute Kish Effective Sample Size ``(sum w_i)^2 / sum(w_i^2)`` for ``w_i = exp(-delta_u_i)``."""
    arr = np.asarray(delta_u, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0.0
    log_w = -arr
    log_sum_w = float(logsumexp(log_w))
    log_sum_w2 = float(logsumexp(2.0 * log_w))
    return float(np.exp(2.0 * log_sum_w - log_sum_w2))


def compute_psis_k(delta_u: NDArray[np.floating]) -> float:
    """Estimate the Pareto-Smoothed Importance Sampling (PSIS) tail index ``k_hat``.

    Fits a Generalized Pareto Distribution (GPD) to the largest ``M`` importance
    weights ``w_i = exp(-delta_u_i)``, where ``M = min(floor(N/5), floor(3*sqrt(N)))``
    (Vehtari et al. 2015/2024).

    Interpretation:
      * ``k_hat < 0.5``  : finite variance; direct reweighting is well-behaved.
      * ``0.5 <= k_hat < 0.7`` : heavy-tailed; proceed with caution.
      * ``k_hat >= 0.7`` : unreliable one-sided EXP; use Tier 1B NEQ switching.
    """
    arr = np.asarray(delta_u, dtype=np.float64).reshape(-1)
    n = arr.size
    if n < 20:
        return float("nan")

    # Shift for numerical safety (scale invariance of GPD shape parameter k)
    log_w = -arr
    shifted_log_w = log_w - float(np.max(log_w))
    w = np.exp(shifted_log_w)

    m = min(n // 5, int(np.floor(3.0 * np.sqrt(n))))
    if m < 5:
        return float("nan")

    sorted_w = np.sort(w)
    threshold = sorted_w[n - m - 1]
    tail = sorted_w[n - m :]
    excess = tail - threshold
    if np.all(excess <= 0.0) or np.std(excess) < 1e-15:
        return 0.0

    try:
        shape_k, _, _ = genpareto.fit(excess, floc=0.0)
        return float(shape_k)
    except Exception:
        return float("nan")


@dataclass
class ReweightingResult:
    """Result and overlap diagnostics for an end-state ``MM -> HyFF`` correction."""

    dG_kj: float
    dG_err_kj: float
    ess: float
    ess_fraction: float
    psis_k: float
    delta_u_std: float
    n_samples: int
    energy_offset_kj: float
    method: str
    delta_u: NDArray[np.float64] = field(repr=False)
    reverse_delta_u: Optional[NDArray[np.float64]] = field(default=None, repr=False)

    @property
    def dG_kcal(self) -> float:
        return self.dG_kj / KCAL_TO_KJ

    @property
    def dG_err_kcal(self) -> float:
        return self.dG_err_kj / KCAL_TO_KJ

    @property
    def is_reliable(self) -> bool:
        """Heuristic overlap check: ``ESS >= 30`` and ``psis_k < 0.7`` (or BAR with overlap)."""
        if self.method in ("neq_crooks_bar", "neq_crooks_bar_two_stage"):
            return bool(np.isfinite(self.dG_err_kj) and self.dG_err_kj < 2.0 * KCAL_TO_KJ)
        k_ok = np.isnan(self.psis_k) or self.psis_k < 0.7
        return bool(self.ess >= 30.0 and k_ok)


@dataclass(frozen=True)
class NEQSwitchingParams:
    """Configuration for Tier 1B Nonequilibrium Switching (NEQ)."""

    n_switches: int = 100
    n_steps: int = 2000
    dt: float = 1.0e-3  # ps (1 fs)
    friction: float = 1.0  # ps^-1
    temperature: float = DEFAULT_TEMP
    schedule: Literal["linear", "cosine"] = "linear"
    seed: int = 2025
    bidirectional: bool = False
    reverse_eq_steps: int = 2000
    reverse_steps_between_frames: int = 200
    use_barostat: bool = False
    use_gpu: Optional[bool] = None

    def __post_init__(self) -> None:
        if self.n_switches < 1:
            raise ValueError(f"n_switches must be >= 1, got {self.n_switches}")
        if self.n_steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {self.n_steps}")
        if self.dt <= 0.0:
            raise ValueError(f"dt must be > 0, got {self.dt}")
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if self.schedule not in ("linear", "cosine"):
            raise ValueError(f"Unknown schedule: {self.schedule}")


def make_switching_schedule(n_steps: int, schedule: Literal["linear", "cosine"] = "linear") -> NDArray[np.float64]:
    """Generate a monotonic switching schedule of length ``n_steps + 1`` from ``0.0`` to ``1.0``."""
    s = np.linspace(0.0, 1.0, n_steps + 1, dtype=np.float64)
    if schedule == "linear":
        return s
    elif schedule == "cosine":
        return 0.5 * (1.0 - np.cos(np.pi * s))
    else:
        raise ValueError(f"Unknown schedule: {schedule}")


def estimate_direct_reweighting(
    delta_u: NDArray[np.floating],
    temperature: float = DEFAULT_TEMP,
    n_bootstrap: int = 200,
    seed: int = 2025,
    energy_offset_kj: float = 0.0,
    method: str = "direct_exp",
) -> ReweightingResult:
    """Compute one-sided EXP free energy estimate, bootstrap error, Kish ESS, and PSIS ``k_hat``."""
    arr = np.asarray(delta_u, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("delta_u must be non-empty")

    kT = BOLTZ * float(temperature)
    df = one_sided_exp_np(arr)
    ess = compute_kish_ess(arr)
    psis_k = compute_psis_k(arr)

    rng = np.random.default_rng(seed)
    boot_dfs = np.empty(n_bootstrap, dtype=np.float64)
    n = arr.size
    for i in range(n_bootstrap):
        sample = arr[rng.integers(0, n, size=n)]
        boot_dfs[i] = one_sided_exp_np(sample)

    df_err = float(np.std(boot_dfs, ddof=1)) if n_bootstrap > 1 else 0.0

    return ReweightingResult(
        dG_kj=df * kT,
        dG_err_kj=df_err * kT,
        ess=ess,
        ess_fraction=ess / float(n),
        psis_k=psis_k,
        delta_u_std=float(np.std(arr)),
        n_samples=n,
        energy_offset_kj=float(energy_offset_kj),
        method=method,
        delta_u=arr.copy(),
    )


def evaluate_ligand_mm_energies_kj(
    ligand_coords_nm: NDArray[np.floating],
    ligand_mm_potentials: list[Any],
    boxes_nm: Optional[NDArray[np.floating]] = None,
    use_gpu: Optional[bool] = None,
) -> NDArray[np.float64]:
    """Evaluate standalone classical intramolecular ligand energies (kJ/mol) over frames."""
    coords = np.asarray(ligand_coords_nm, dtype=np.float64)
    if coords.ndim == 2:
        coords = coords[None, :, :]
    n_frames = coords.shape[0]
    if boxes_nm is None:
        boxes = np.broadcast_to(np.eye(3, dtype=np.float64) * 100.0, (n_frames, 3, 3)).copy()
    else:
        boxes = np.asarray(boxes_nm, dtype=np.float64)
        if boxes.ndim == 2:
            boxes = np.broadcast_to(boxes[None, :, :], (n_frames, 3, 3)).copy()

    gpu_enabled = _has_cuda_custom_ops() if use_gpu is None else use_gpu
    energies = np.zeros(n_frames, dtype=np.float64)

    if gpu_enabled:
        from tmd.potentials import make_summed_potential

        summed_bp = make_summed_potential(ligand_mm_potentials).to_gpu(np.float64).bound_impl
        _, u_arr = summed_bp.execute_batch(
            np.ascontiguousarray(coords, dtype=np.float64),
            np.ascontiguousarray(boxes, dtype=np.float64),
            compute_du_dx=False,
            compute_u=True,
        )
        energies[:] = np.asarray(u_arr, dtype=np.float64)
    else:
        for i in range(n_frames):
            x_i = coords[i]
            box_i = boxes[i]
            total = 0.0
            for bp in ligand_mm_potentials:
                total += float(bp(x_i, box_i))
            energies[i] = total

    return energies


def reweight_endstate_frames(
    coords_nm: NDArray[np.floating],
    boxes_nm: Optional[NDArray[np.floating]],
    mol: Chem.Mol,
    ff: Any,
    hyff_model: HyFFEnergyModel,
    real_atom_idxs: Optional[NDArray[np.int32]] = None,
    temperature: float = DEFAULT_TEMP,
    energy_offset_kj: Optional[float] = None,
    batch_size: int = 64,
    n_bootstrap: int = 200,
    seed: int = 2025,
    use_gpu: Optional[bool] = None,
) -> ReweightingResult:
    """Tier 1A: Direct single-step ``MM -> HyFF`` end-state reweighting on saved frames.

    Parameters
    ----------
    coords_nm:
        ``(N_frames, N_atoms, 3)`` trajectory coordinates in nm.
    boxes_nm:
        ``(N_frames, 3, 3)`` box vectors in nm, or ``None`` for vacuum.
    mol:
        Real RDKit molecule at this endpoint (no dummy atoms).
    ff:
        Classical TMD :class:`~tmd.ff.Forcefield` used to generate the trajectory.
    hyff_model:
        Target :class:`HyFFEnergyModel`.
    real_atom_idxs:
        Indices of ``mol``'s real atoms inside ``coords_nm`` (strips host & dummy atoms).
        If ``None``, assumes ``coords_nm`` contains only ``mol``'s atoms in RDKit order.
    """
    arr = np.asarray(coords_nm, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if real_atom_idxs is not None:
        lig_coords = arr[:, np.asarray(real_atom_idxs, dtype=np.int32), :]
    else:
        lig_coords = arr

    bond_idxs = get_mol_bond_indices(mol)
    lig_coords_unwrapped = unwrap_molecule_coords(lig_coords, bond_idxs, boxes_nm)

    if energy_offset_kj is None:
        energy_offset_kj = hyff_model.compute_reference_offset_kj(mol, ref_coords_nm=lig_coords_unwrapped[0])

    lig_mm_bps = build_ligand_intramolecular_mm_potentials(mol, ff)
    # Evaluate standalone intramolecular MM energies on unwrapped coords in a large box
    u_mm_kj = evaluate_ligand_mm_energies_kj(lig_coords_unwrapped, lig_mm_bps, boxes_nm=None, use_gpu=use_gpu)
    u_hyff_kj = hyff_model.evaluate_batch_kj(
        lig_coords_unwrapped, mol, batch_size=batch_size, energy_offset_kj=energy_offset_kj
    )

    beta = 1.0 / (BOLTZ * float(temperature))
    delta_u = beta * (u_hyff_kj - u_mm_kj)
    return estimate_direct_reweighting(
        delta_u,
        temperature=temperature,
        n_bootstrap=n_bootstrap,
        seed=seed,
        energy_offset_kj=energy_offset_kj,
        method="direct_exp",
    )


def _select_switch_frames(
    coords_nm: NDArray[np.floating],
    boxes_nm: Optional[NDArray[np.floating]],
    n_switches: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Select ``n_switches`` evenly spaced starting frames from a trajectory."""
    arr = np.asarray(coords_nm, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    n_avail = arr.shape[0]
    if n_switches <= n_avail:
        idxs = np.linspace(0, n_avail - 1, n_switches, dtype=np.int64)
    else:
        # Cycle evenly if user requests more switches than stored frames (different velocity seeds)
        idxs = np.arange(n_switches, dtype=np.int64) % n_avail
    sel_coords = arr[idxs]
    if boxes_nm is None:
        sel_boxes = np.broadcast_to(np.eye(3, dtype=np.float64) * 10.0, (n_switches, 3, 3)).copy()
    else:
        b_arr = np.asarray(boxes_nm, dtype=np.float64)
        if b_arr.ndim == 2:
            sel_boxes = np.broadcast_to(b_arr[None, :, :], (n_switches, 3, 3)).copy()
        else:
            sel_boxes = b_arr[idxs]
    return sel_coords, sel_boxes


def _sample_maxwell_boltzmann_velocities(
    masses: NDArray[np.float64],
    temperature: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    kT = BOLTZ * float(temperature)
    sigma = np.sqrt(kT / masses)[:, None]
    return rng.normal(0.0, 1.0, size=(len(masses), 3)) * sigma


def _strip_dummy_atoms_from_frame(
    frame_nm: NDArray[np.float64],
    n_host_atoms: int,
    real_ligand_idxs: NDArray[np.int32],
) -> NDArray[np.float64]:
    """Build dummy-atom-free ``[host..., real_ligand...]`` coordinate array."""
    if n_host_atoms == 0:
        return frame_nm[real_ligand_idxs].copy()
    return np.concatenate([frame_nm[:n_host_atoms], frame_nm[real_ligand_idxs]], axis=0)


def _run_neq_switches_gpu(
    mlmm_sys: EndpointMLMMSystem,
    start_coords: NDArray[np.float64],
    start_boxes: NDArray[np.float64],
    lambdas: NDArray[np.float64],
    params: NEQSwitchingParams,
    rng: np.random.Generator,
    sample_interval: Optional[int] = None,
    sample_start_step: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], Optional[tuple[NDArray[np.float64], NDArray[np.float64]]]]:
    """Run Tier 1B NEQ switches natively on GPU via ``Context_f32`` + ``DLPackPotential_f32``."""
    from tmd.lib import LangevinIntegrator, custom_ops
    from tmd.md.barostat.utils import get_bond_list, get_group_indices
    from tmd.potentials import HarmonicBond

    n_switches = start_coords.shape[0]
    n_steps = len(lambdas) - 1
    beta = 1.0 / (BOLTZ * float(params.temperature))

    # Build GPU bound potentials once and reuse across all switches
    host_bps_gpu = [bp.to_gpu(np.float32).bound_impl for bp in mlmm_sys.host_potentials]
    lig_mm_bps_gpu = [bp.to_gpu(np.float32).bound_impl for bp in mlmm_sys.ligand_mm_potentials]
    hyff_bp_gpu = mlmm_sys.hyff_potential.bind(np.array([lambdas[0]], dtype=np.float32)).to_gpu(np.float32).bound_impl

    # Standalone float64 ligand-only potentials (M atoms instead of N) for fast,
    # accurate protocol-work energy differences without transferring host coords.
    from tmd.potentials import make_summed_potential

    lig_mm_summed_u = make_summed_potential(mlmm_sys.ligand_only_mm_potentials).to_gpu(np.float64).bound_impl
    hyff_lig_u = (
        mlmm_sys.ligand_only_hyff_potential.bind(np.array([1.0], dtype=np.float64)).to_gpu(np.float64).bound_impl
    )
    large_box = np.eye(3, dtype=np.float64) * 100.0
    lig_idxs = mlmm_sys.ligand_idxs
    bond_idxs = mlmm_sys.bond_idxs_for_unwrapping
    has_host = len(mlmm_sys.host_potentials) > 0

    all_bps_gpu = host_bps_gpu + lig_mm_bps_gpu + [hyff_bp_gpu]

    intg = LangevinIntegrator(
        params.temperature,
        params.dt,
        params.friction,
        mlmm_sys.masses.astype(np.float32),
        int(rng.integers(0, 2**31 - 1)),
    ).impl()

    movers = []
    if params.use_barostat and len(mlmm_sys.host_potentials) > 0:
        bond_lists = []
        for bp in mlmm_sys.host_potentials + mlmm_sys.ligand_mm_potentials:
            if isinstance(bp.potential, HarmonicBond):
                bond_lists.extend(get_bond_list(bp.potential))
        group_idxs = [list(map(int, g)) for g in get_group_indices(bond_lists, mlmm_sys.num_atoms)]
        baro = custom_ops.MonteCarloBarostat_f32(
            mlmm_sys.num_atoms,
            DEFAULT_PRESSURE,
            params.temperature,
            group_idxs,
            25,
            all_bps_gpu,
            int(rng.integers(0, 2**31 - 1)),
            False,
            0.01,
        )
        movers.append(baro)

    v0_init = _sample_maxwell_boltzmann_velocities(mlmm_sys.masses, params.temperature, rng).astype(np.float32)
    ctxt = custom_ops.Context_f32(
        np.ascontiguousarray(start_coords[0], dtype=np.float32),
        np.ascontiguousarray(v0_init, dtype=np.float32),
        np.ascontiguousarray(start_boxes[0], dtype=np.float32),
        intg,
        all_bps_gpu,
        movers=movers,
    )

    works = np.zeros(n_switches, dtype=np.float64)
    final_coords = np.empty_like(start_coords, dtype=np.float64)
    final_boxes = np.empty_like(start_boxes, dtype=np.float64)
    collected_lig_coords: list[NDArray[np.float64]] = []
    collected_boxes: list[NDArray[np.float64]] = []

    def _set_lambda(lam_val: float) -> None:
        mm_scale = 1.0 - lam_val
        for bp_py, base_p, bp_gpu in zip(
            mlmm_sys.ligand_mm_potentials, mlmm_sys.ligand_mm_base_params, lig_mm_bps_gpu
        ):
            scaled = scale_mm_intramolecular_params(bp_py.potential, base_p, mm_scale).astype(np.float32)
            bp_gpu.set_params(scaled)
        hyff_bp_gpu.set_params(np.array([lam_val], dtype=np.float32))

    def _delta_u_kj(x_f64: NDArray[np.float64], box_f64: NDArray[np.float64]) -> float:
        x_lig = x_f64[lig_idxs]
        if has_host:
            x_lig = unwrap_molecule_coords(x_lig, bond_idxs, box_f64)
        x_lig_c = np.ascontiguousarray(x_lig, dtype=np.float64)
        _, u_mm = lig_mm_summed_u.execute(x_lig_c, large_box, compute_du_dx=False, compute_u=True)
        _, u_hyff = hyff_lig_u.execute(x_lig_c, large_box, compute_du_dx=False, compute_u=True)
        return float(np.asarray(u_hyff).item()) - float(np.asarray(u_mm).item())

    for s_idx in range(n_switches):
        _set_lambda(float(lambdas[0]))
        v0 = _sample_maxwell_boltzmann_velocities(mlmm_sys.masses, params.temperature, rng).astype(np.float32)
        ctxt.set_x_t(np.ascontiguousarray(start_coords[s_idx], dtype=np.float32))
        ctxt.set_v_t(np.ascontiguousarray(v0, dtype=np.float32))
        ctxt.set_box(np.ascontiguousarray(start_boxes[s_idx], dtype=np.float32))

        w_acc = 0.0
        ctxt.initialize()
        for t in range(n_steps):
            dlam = float(lambdas[t + 1] - lambdas[t])
            if dlam != 0.0:
                x_cur = np.asarray(ctxt.get_x_t(), dtype=np.float64)
                box_cur = np.asarray(ctxt.get_box(), dtype=np.float64)
                w_acc += beta * dlam * _delta_u_kj(x_cur, box_cur)
                _set_lambda(float(lambdas[t + 1]))
            ctxt.step()
            if (
                sample_interval is not None
                and sample_interval > 0
                and (t + 1) >= sample_start_step
                and (t + 1 - sample_start_step) % sample_interval == 0
            ):
                x_snap = np.asarray(ctxt.get_x_t(), dtype=np.float64)
                box_snap = np.asarray(ctxt.get_box(), dtype=np.float64)
                collected_lig_coords.append(x_snap[lig_idxs].copy())
                collected_boxes.append(box_snap.copy())
        ctxt.finalize()

        works[s_idx] = w_acc
        final_coords[s_idx] = np.asarray(ctxt.get_x_t(), dtype=np.float64)
        final_boxes[s_idx] = np.asarray(ctxt.get_box(), dtype=np.float64)

    extra_samples = (
        (np.stack(collected_lig_coords, axis=0), np.stack(collected_boxes, axis=0))
        if collected_lig_coords
        else None
    )
    return works, final_coords, final_boxes, extra_samples


def run_neq_switches_cpu(
    eval_u0_and_grad: Callable[[NDArray[np.float64], NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    eval_u1_and_grad: Callable[[NDArray[np.float64], NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    masses: NDArray[np.float64],
    start_coords: NDArray[np.float64],
    start_boxes: NDArray[np.float64],
    lambdas: NDArray[np.float64],
    params: NEQSwitchingParams,
    rng: np.random.Generator,
    eval_host_and_grad: Optional[
        Callable[[NDArray[np.float64], NDArray[np.float64]], tuple[float, NDArray[np.float64]]]
    ] = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Reference BAOAB Langevin NEQ switching engine on CPU (identical algorithm to TMD's CUDA integrator).

    Integrates ``U(lam, x) = U_host(x) + (1 - lam) * U_0(x) + lam * U_1(x)`` along
    ``lambdas[0 .. n_steps]`` and accumulates exact protocol work:
        ``W = beta * sum_{t=0}^{T-1} (lambdas[t+1] - lambdas[t]) * (U_1(x_t) - U_0(x_t))``
    """
    n_switches = start_coords.shape[0]
    n_steps = len(lambdas) - 1
    dt = float(params.dt)
    half_dt = 0.5 * dt
    kT = BOLTZ * float(params.temperature)
    beta = 1.0 / kT

    masses_arr = np.asarray(masses, dtype=np.float64)
    ca = float(np.exp(-params.friction * dt))
    cbs = (dt / masses_arr)[:, None]
    ccs = (np.sqrt(1.0 - np.exp(-2.0 * params.friction * dt)) * np.sqrt(kT / masses_arr))[:, None]

    works = np.zeros(n_switches, dtype=np.float64)
    final_coords = np.empty_like(start_coords, dtype=np.float64)
    final_boxes = np.empty_like(start_boxes, dtype=np.float64)
    collected_lig_coords: list[NDArray[np.float64]] = []
    collected_boxes: list[NDArray[np.float64]] = []

    for s_idx in range(n_switches):
        x = np.array(start_coords[s_idx], dtype=np.float64, copy=True)
        box = np.array(start_boxes[s_idx], dtype=np.float64, copy=True)
        v = _sample_maxwell_boltzmann_velocities(masses_arr, params.temperature, rng)

        w_acc = 0.0
        for t in range(n_steps):
            lam_next = float(lambdas[t + 1])
            dlam = float(lambdas[t + 1] - lambdas[t])

            u0, du0_dx = eval_u0_and_grad(x, box)
            u1, du1_dx = eval_u1_and_grad(x, box)
            # Exact work increment at fixed x_t for lambda_t -> lambda_{t+1}
            w_acc += beta * dlam * (u1 - u0)

            du_dx = (1.0 - lam_next) * du0_dx + lam_next * du1_dx
            if eval_host_and_grad is not None:
                _, du_host_dx = eval_host_and_grad(x, box)
                du_dx = du_dx + du_host_dx

            # BAOAB step (matches tmd/cpp/src/kernels/k_integrator.cuh)
            v_mid = v - cbs * du_dx
            noise = rng.normal(0.0, 1.0, size=v.shape)
            v = ca * v_mid + ccs * noise
            x = x + half_dt * (v_mid + v)

        works[s_idx] = w_acc
        final_coords[s_idx] = x
        final_boxes[s_idx] = box

    return works, final_coords, final_boxes


def _make_jax_potentials_u_and_grad(
    potentials: list[Any],
) -> Callable[[NDArray[np.float64], NDArray[np.float64]], tuple[float, NDArray[np.float64]]]:
    """Build a CPU/JAX ``(u, du_dx)`` callable from a list of TMD ``BoundPotential``s."""
    import jax

    def _total_u(x, box):
        total = 0.0
        for bp in potentials:
            total = total + bp(x, box)
        return total

    vg = jax.value_and_grad(_total_u, argnums=0)

    def _eval(x_np: NDArray[np.float64], box_np: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        val, grad = vg(x_np, box_np)
        return float(val), np.asarray(grad, dtype=np.float64)

    return _eval


def run_neq_endstate_correction(
    coords_nm: NDArray[np.floating],
    boxes_nm: Optional[NDArray[np.floating]],
    mol: Chem.Mol,
    ff: Any,
    hyff_model: HyFFEnergyModel,
    host_config: Optional[Any] = None,
    real_atom_idxs: Optional[NDArray[np.int32]] = None,
    neq_params: NEQSwitchingParams = NEQSwitchingParams(),
    energy_offset_kj: Optional[float] = None,
    stage2_model: Optional[HyFFEnergyModel] = None,
    stage2_energy_offset_kj: Optional[float] = None,
    n_bootstrap: int = 200,
) -> ReweightingResult:
    """Tier 1B: Nonequilibrium switching ``MM -> HyFF`` end-state correction.

    Uses TMD's GPU ``Context_f32`` + ``DLPackPotential_f32`` when compiled CUDA
    ``custom_ops`` is available (or exact CPU BAOAB Langevin otherwise).

    Supports:
      * **Unidirectional Jarzynski EXP** (default, ``bidirectional=False``)
      * **Bidirectional Crooks BAR** (``bidirectional=True``)
      * **Two-Stage Protocol** (``stage2_model`` provided): switches
        ``MM --(NEQ)--> hyff_model`` (e.g. ``mol-flash``/``moderato``) and
        reweights final switched configurations to ``stage2_model`` (e.g.
        ``mol-pro``) using the exact path-ensemble identity:
        ``W_{0->2} = W_{0->1} + beta * (U_2(x_T) - U_1(x_T))``.
    """
    arr = np.asarray(coords_nm, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]

    n_host = 0 if host_config is None else int(len(host_config.masses))
    if real_atom_idxs is not None:
        real_idxs = np.asarray(real_atom_idxs, dtype=np.int32)
        stripped = np.stack(
            [_strip_dummy_atoms_from_frame(arr[i], n_host, real_idxs) for i in range(arr.shape[0])],
            axis=0,
        )
    else:
        stripped = arr

    start_coords, start_boxes = _select_switch_frames(stripped, boxes_nm, neq_params.n_switches)

    # Unwrap ligand coordinates in starting frames before ML/MM switching
    bond_idxs = get_mol_bond_indices(mol)
    for i in range(start_coords.shape[0]):
        lig_slice = start_coords[i, n_host:, :]
        start_coords[i, n_host:, :] = unwrap_molecule_coords(
            lig_slice, bond_idxs, None if host_config is None else start_boxes[i]
        )

    if energy_offset_kj is None:
        energy_offset_kj = hyff_model.compute_reference_offset_kj(mol, ref_coords_nm=start_coords[0, n_host:, :])

    mlmm_sys = build_endpoint_mlmm_system(
        mol=mol,
        ff=ff,
        hyff_model=hyff_model,
        host_config=host_config,
        energy_offset_kj=energy_offset_kj,
        use_hmr=False,
        num_systems=1,
    )

    lambdas_fwd = make_switching_schedule(neq_params.n_steps, neq_params.schedule)
    rng = np.random.default_rng(neq_params.seed)
    use_gpu = _has_cuda_custom_ops() if neq_params.use_gpu is None else neq_params.use_gpu

    def _run_direction(
        init_x: NDArray[np.float64],
        init_box: NDArray[np.float64],
        sched: NDArray[np.float64],
        sample_interval: Optional[int] = None,
        sample_start_step: int = 0,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        Optional[tuple[NDArray[np.float64], NDArray[np.float64]]],
    ]:
        if use_gpu:
            return _run_neq_switches_gpu(
                mlmm_sys,
                init_x,
                init_box,
                sched,
                neq_params,
                rng,
                sample_interval=sample_interval,
                sample_start_step=sample_start_step,
            )

        eval_u0 = _make_jax_potentials_u_and_grad(mlmm_sys.ligand_mm_potentials)
        eval_host = _make_jax_potentials_u_and_grad(mlmm_sys.host_potentials) if mlmm_sys.host_potentials else None

        def _eval_u1(x_np: NDArray[np.float64], box_np: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
            du_dx, _, u_val = mlmm_sys.hyff_potential.execute_host(
                x_np,
                np.array([1.0], dtype=np.float64),
                box_np,
                compute_du_dx=True,
                compute_du_dp=False,
                compute_u=True,
            )
            assert du_dx is not None and u_val is not None
            return float(u_val), du_dx

        w_out, fc_out, fb_out = run_neq_switches_cpu(
            eval_u0,
            _eval_u1,
            mlmm_sys.masses,
            init_x,
            init_box,
            sched,
            neq_params,
            rng,
            eval_host_and_grad=eval_host,
        )
        return w_out, fc_out, fb_out, None

    w_fwd, final_coords, final_boxes, _ = _run_direction(start_coords, start_boxes, lambdas_fwd)

    # Unidirectional two-stage path-ensemble identity (when bidirectional=False)
    if stage2_model is not None and not neq_params.bidirectional:
        final_lig_coords = np.stack(
            [
                unwrap_molecule_coords(
                    final_coords[i, n_host:, :], bond_idxs, None if host_config is None else final_boxes[i]
                )
                for i in range(final_coords.shape[0])
            ],
            axis=0,
        )
        if stage2_energy_offset_kj is None:
            stage2_energy_offset_kj = stage2_model.compute_reference_offset_kj(mol, ref_coords_nm=final_lig_coords[0])
        u1_kj = hyff_model.evaluate_batch_kj(final_lig_coords, mol, energy_offset_kj=energy_offset_kj)
        u2_kj = stage2_model.evaluate_batch_kj(final_lig_coords, mol, energy_offset_kj=stage2_energy_offset_kj)
        beta = 1.0 / (BOLTZ * float(neq_params.temperature))
        w_combined = w_fwd + beta * (u2_kj - u1_kj)
        return estimate_direct_reweighting(
            w_combined,
            temperature=neq_params.temperature,
            n_bootstrap=n_bootstrap,
            seed=neq_params.seed + 1,
            energy_offset_kj=stage2_energy_offset_kj,
            method="neq_two_stage_exp",
        )

    if not neq_params.bidirectional:
        return estimate_direct_reweighting(
            w_fwd,
            temperature=neq_params.temperature,
            n_bootstrap=n_bootstrap,
            seed=neq_params.seed + 1,
            energy_offset_kj=energy_offset_kj,
            method="neq_jarzynski_exp",
        )

    # Bidirectional Crooks BAR: equilibrate at lambda_ml = 1 starting from switched end-frames,
    # then run reverse switches lambda_ml: 1 -> 0.
    rev_init_x = final_coords.copy()
    rev_init_box = final_boxes.copy()
    eq_stage2_samples: Optional[tuple[NDArray[np.float64], NDArray[np.float64]]] = None
    if neq_params.reverse_eq_steps > 0:
        const_one_sched = np.ones(neq_params.reverse_eq_steps + 1, dtype=np.float64)
        sample_every = neq_params.reverse_steps_between_frames if stage2_model is not None else None
        sample_from = neq_params.reverse_eq_steps // 2
        _, rev_init_x, rev_init_box, eq_stage2_samples = _run_direction(
            rev_init_x,
            rev_init_box,
            const_one_sched,
            sample_interval=sample_every,
            sample_start_step=sample_from,
        )

    lambdas_rev = lambdas_fwd[::-1].copy()
    w_rev, _, _, _ = _run_direction(rev_init_x, rev_init_box, lambdas_rev)

    kT = BOLTZ * float(neq_params.temperature)
    df_bar, df_bar_err = solve_bar_np(w_fwd, w_rev)

    # Bootstrap pessimistic error (matching TMD's bar_with_pessimistic_uncertainty convention)
    boot_rng = np.random.default_rng(neq_params.seed + 2)
    boot_dfs = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        wf_b = w_fwd[boot_rng.integers(0, len(w_fwd), size=len(w_fwd))]
        wr_b = w_rev[boot_rng.integers(0, len(w_rev), size=len(w_rev))]
        boot_dfs[i], _ = solve_bar_np(wf_b, wr_b)
    boot_err = float(np.std(boot_dfs, ddof=1)) if n_bootstrap > 1 else 0.0
    pessimistic_err = max(df_bar_err if np.isfinite(df_bar_err) else 0.0, boot_err)

    stage1_dG_kj = df_bar * kT
    stage1_err_kj = pessimistic_err * kT

    # Bidirectional Two-Stage: Stage 1 Crooks BAR (MM <-> fast HyFF) +
    # Stage 2 direct EXP (fast HyFF -> accurate HyFF) on equilibrated lambda_ml=1 samples!
    if stage2_model is not None:
        if eq_stage2_samples is not None:
            raw_lig_coords, raw_boxes = eq_stage2_samples
            eq_lig_coords = np.stack(
                [
                    unwrap_molecule_coords(
                        raw_lig_coords[i], bond_idxs, None if host_config is None else raw_boxes[i]
                    )
                    for i in range(raw_lig_coords.shape[0])
                ],
                axis=0,
            )
        else:
            eq_lig_coords = np.stack(
                [
                    unwrap_molecule_coords(
                        rev_init_x[i, n_host:, :], bond_idxs, None if host_config is None else rev_init_box[i]
                    )
                    for i in range(rev_init_x.shape[0])
                ],
                axis=0,
            )
        if stage2_energy_offset_kj is None:
            stage2_energy_offset_kj = stage2_model.compute_reference_offset_kj(mol, ref_coords_nm=eq_lig_coords[0])
        u1_kj = hyff_model.evaluate_batch_kj(eq_lig_coords, mol, energy_offset_kj=energy_offset_kj)
        u2_kj = stage2_model.evaluate_batch_kj(eq_lig_coords, mol, energy_offset_kj=stage2_energy_offset_kj)
        beta = 1.0 / kT
        stage2_res = estimate_direct_reweighting(
            beta * (u2_kj - u1_kj),
            temperature=neq_params.temperature,
            n_bootstrap=n_bootstrap,
            seed=neq_params.seed + 3,
            energy_offset_kj=stage2_energy_offset_kj,
            method="stage2_exp",
        )
        # Note: u1_kj already subtracted energy_offset_kj, and stage1_dG_kj also subtracted
        # energy_offset_kj (i.e. stage1_dG_kj = dG(MM -> U1 - E0_1), stage2_dG_kj = dG(U1 - E0_1 -> U2 - E0_2)),
        # so their sum is identically dG(MM -> U2 - E0_2)!
        return ReweightingResult(
            dG_kj=stage1_dG_kj + stage2_res.dG_kj,
            dG_err_kj=float(np.hypot(stage1_err_kj, stage2_res.dG_err_kj)),
            ess=stage2_res.ess,
            ess_fraction=stage2_res.ess_fraction,
            psis_k=stage2_res.psis_k,
            delta_u_std=float(np.std(w_fwd)),
            n_samples=len(w_fwd),
            energy_offset_kj=stage2_energy_offset_kj,
            method="neq_crooks_bar_two_stage",
            delta_u=w_fwd,
            reverse_delta_u=w_rev,
        )

    return ReweightingResult(
        dG_kj=stage1_dG_kj,
        dG_err_kj=stage1_err_kj,
        ess=compute_kish_ess(w_fwd),
        ess_fraction=compute_kish_ess(w_fwd) / float(len(w_fwd)),
        psis_k=compute_psis_k(w_fwd),
        delta_u_std=float(np.std(w_fwd)),
        n_samples=len(w_fwd),
        energy_offset_kj=energy_offset_kj,
        method="neq_crooks_bar",
        delta_u=w_fwd,
        reverse_delta_u=w_rev,
    )


@dataclass
class RBFEHyFFCorrectionResult:
    """Combined classical + HyFF end-state corrected RBFE result for an edge ``A -> B``."""

    ddG_mm_kj: float
    ddG_mm_err_kj: float
    ddG_corr_kj: float
    ddG_corr_err_kj: float
    ddG_hyff_kj: float
    ddG_hyff_err_kj: float
    solvent_a: ReweightingResult
    solvent_b: ReweightingResult
    complex_a: ReweightingResult
    complex_b: ReweightingResult

    @property
    def ddG_mm_kcal(self) -> float:
        return self.ddG_mm_kj / KCAL_TO_KJ

    @property
    def ddG_hyff_kcal(self) -> float:
        return self.ddG_hyff_kj / KCAL_TO_KJ

    @property
    def ddG_corr_kcal(self) -> float:
        return self.ddG_corr_kj / KCAL_TO_KJ

    @property
    def ddG_hyff_err_kcal(self) -> float:
        return self.ddG_hyff_err_kj / KCAL_TO_KJ

    @property
    def all_endpoints_reliable(self) -> bool:
        return all(
            ep.is_reliable for ep in (self.solvent_a, self.solvent_b, self.complex_a, self.complex_b)
        )


def combine_rbfe_hyff_corrections(
    dG_mm_solvent_kj: float,
    dG_mm_solvent_err_kj: float,
    dG_mm_complex_kj: float,
    dG_mm_complex_err_kj: float,
    solvent_a: ReweightingResult,
    solvent_b: ReweightingResult,
    complex_a: ReweightingResult,
    complex_b: ReweightingResult,
) -> RBFEHyFFCorrectionResult:
    """Combine classical RBFE leg free energies with HyFF endpoint corrections.

    Explicitly restores each endpoint's ``energy_offset_kj`` inside the
    ``complex - solvent`` difference for each ligand so even independently
    calibrated offsets cancel identically:

        corr(L) = (dG_complex(L) + E0_complex(L)) - (dG_solvent(L) + E0_solvent(L))
        ddG_corr = corr(B) - corr(A)
        ddG_HyFF = (dG_mm_complex - dG_mm_solvent) + ddG_corr
    """
    ddG_mm_kj = float(dG_mm_complex_kj - dG_mm_solvent_kj)
    ddG_mm_err_kj = float(np.hypot(dG_mm_complex_err_kj, dG_mm_solvent_err_kj))

    corr_a_kj = (complex_a.dG_kj + complex_a.energy_offset_kj) - (solvent_a.dG_kj + solvent_a.energy_offset_kj)
    corr_b_kj = (complex_b.dG_kj + complex_b.energy_offset_kj) - (solvent_b.dG_kj + solvent_b.energy_offset_kj)
    ddG_corr_kj = float(corr_b_kj - corr_a_kj)

    ddG_corr_err_kj = float(
        np.linalg.norm([solvent_a.dG_err_kj, solvent_b.dG_err_kj, complex_a.dG_err_kj, complex_b.dG_err_kj])
    )
    ddG_hyff_kj = ddG_mm_kj + ddG_corr_kj
    ddG_hyff_err_kj = float(np.hypot(ddG_mm_err_kj, ddG_corr_err_kj))

    return RBFEHyFFCorrectionResult(
        ddG_mm_kj=ddG_mm_kj,
        ddG_mm_err_kj=ddG_mm_err_kj,
        ddG_corr_kj=ddG_corr_kj,
        ddG_corr_err_kj=ddG_corr_err_kj,
        ddG_hyff_kj=ddG_hyff_kj,
        ddG_hyff_err_kj=ddG_hyff_err_kj,
        solvent_a=solvent_a,
        solvent_b=solvent_b,
        complex_a=complex_a,
        complex_b=complex_b,
    )


def reweight_rbfe_edge_directory(
    edge_dir: Any,
    hyff_model: HyFFEnergyModel,
    mode: Literal["direct", "neq", "two_stage"] = "neq",
    stage2_model: Optional[HyFFEnergyModel] = None,
    neq_params: NEQSwitchingParams = NEQSwitchingParams(),
    temperature: float = DEFAULT_TEMP,
    batch_size: int = 64,
    n_bootstrap: int = 200,
) -> RBFEHyFFCorrectionResult:
    """Post-process an RBFE edge output directory produced by ``examples/run_rbfe_legs.py``.

    Expects ``edge_dir`` to contain ``mols.sdf``, ``core.pkl``, ``ff.py``, and
    ``solvent/`` + ``complex/`` subdirectories each holding ``results.npz``,
    ``lambda0_traj.npz``, ``lambda1_traj.npz``, and ``host_config.pkl``.
    """
    import pickle
    from pathlib import Path

    from tmd.fe.hyff import get_endstate_real_atom_idxs
    from tmd.ff import Forcefield

    edge_path = Path(edge_dir)
    suppl = Chem.SDMolSupplier(str(edge_path / "mols.sdf"), removeHs=False)
    mols = [m for m in suppl if m is not None]
    if len(mols) != 2:
        raise ValueError(f"Expected 2 molecules in {edge_path / 'mols.sdf'}, found {len(mols)}")
    mol_a, mol_b = mols

    with open(edge_path / "core.pkl", "rb") as fh:
        core = pickle.load(fh)

    ff = Forcefield.load_from_file(edge_path / "ff.py")

    if mode == "two_stage" and stage2_model is None:
        raise ValueError("mode='two_stage' requires stage2_model")

    # Shared per-molecule reference offsets so solvent and complex use identical offsets
    ref_offset_a = hyff_model.compute_reference_offset_kj(mol_a)
    ref_offset_b = hyff_model.compute_reference_offset_kj(mol_b)
    stage2_offset_a = stage2_model.compute_reference_offset_kj(mol_a) if stage2_model is not None else None
    stage2_offset_b = stage2_model.compute_reference_offset_kj(mol_b) if stage2_model is not None else None

    def _run_leg(leg_name: str) -> tuple[float, float, ReweightingResult, ReweightingResult]:
        leg_path = edge_path / leg_name
        leg_res = dict(np.load(leg_path / "results.npz"))
        dG_mm = float(leg_res["pred_dg"])
        dG_mm_err = float(leg_res["pred_dg_err"])

        host_config_path = leg_path / "host_config.pkl"
        host_config = None
        if host_config_path.is_file():
            with open(host_config_path, "rb") as fh:
                host_config = pickle.load(fh)

        n_host = 0 if host_config is None else int(len(host_config.masses))

        endpoints: list[ReweightingResult] = []
        for lamb, traj_name, offset, s2_offset in (
            (0.0, "lambda0_traj.npz", ref_offset_a, stage2_offset_a),
            (1.0, "lambda1_traj.npz", ref_offset_b, stage2_offset_b),
        ):
            traj = np.load(leg_path / traj_name)
            coords = traj["coords"]
            boxes = traj["boxes"]
            n_total = coords.shape[1]
            ligand_idxs = np.arange(n_host, n_total, dtype=np.int32)
            real_mol, real_atom_idxs = get_endstate_real_atom_idxs(mol_a, mol_b, core, lamb, ligand_idxs)

            if mode == "direct":
                res = reweight_endstate_frames(
                    coords_nm=coords,
                    boxes_nm=boxes,
                    mol=real_mol,
                    ff=ff,
                    hyff_model=hyff_model,
                    real_atom_idxs=real_atom_idxs,
                    temperature=temperature,
                    energy_offset_kj=offset,
                    batch_size=batch_size,
                    n_bootstrap=n_bootstrap,
                )
            else:
                res = run_neq_endstate_correction(
                    coords_nm=coords,
                    boxes_nm=boxes,
                    mol=real_mol,
                    ff=ff,
                    hyff_model=hyff_model,
                    host_config=host_config,
                    real_atom_idxs=real_atom_idxs,
                    neq_params=neq_params,
                    energy_offset_kj=offset,
                    stage2_model=stage2_model if mode == "two_stage" else None,
                    stage2_energy_offset_kj=s2_offset,
                    n_bootstrap=n_bootstrap,
                )
            endpoints.append(res)

        np.savez_compressed(
            leg_path / "hyff_reweighting.npz",
            mode=mode,
            model=hyff_model.name,
            stage2_model=stage2_model.name if stage2_model is not None else "",
            dG_corr_a_kj=endpoints[0].dG_kj,
            dG_corr_a_err_kj=endpoints[0].dG_err_kj,
            ess_a=endpoints[0].ess,
            psis_k_a=endpoints[0].psis_k,
            offset_a_kj=endpoints[0].energy_offset_kj,
            dG_corr_b_kj=endpoints[1].dG_kj,
            dG_corr_b_err_kj=endpoints[1].dG_err_kj,
            ess_b=endpoints[1].ess,
            psis_k_b=endpoints[1].psis_k,
            offset_b_kj=endpoints[1].energy_offset_kj,
        )
        return dG_mm, dG_mm_err, endpoints[0], endpoints[1]

    dG_solv, dG_solv_err, solv_a, solv_b = _run_leg("solvent")
    dG_comp, dG_comp_err, comp_a, comp_b = _run_leg("complex")

    return combine_rbfe_hyff_corrections(
        dG_mm_solvent_kj=dG_solv,
        dG_mm_solvent_err_kj=dG_solv_err,
        dG_mm_complex_kj=dG_comp,
        dG_mm_complex_err_kj=dG_comp_err,
        solvent_a=solv_a,
        solvent_b=solv_b,
        complex_a=comp_a,
        complex_b=comp_b,
    )
