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

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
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
        """Heuristic overlap check across all reweighting / NEQ methods.

        * ``neq_crooks_bar``: finite BAR stderr < 2 kcal/mol and overlapping
          forward/reverse work distributions (when reverse works are present).
        * ``neq_crooks_bar_two_stage``: satisfies BOTH BAR reliability AND
          Stage 2 single-step overlap (``ess >= 30`` and ``psis_k < 0.7``).
        * Direct / Jarzynski EXP: ``ess >= 30`` and ``psis_k < 0.7``.
        """
        if self.method in ("neq_crooks_bar", "neq_crooks_bar_two_stage"):
            bar_ok = bool(np.isfinite(self.dG_err_kj) and self.dG_err_kj < 2.0 * KCAL_TO_KJ)
            if bar_ok and self.reverse_delta_u is not None and self.reverse_delta_u.size > 0:
                # Forward works W_F and negated reverse works -W_R must overlap
                neg_rev = -self.reverse_delta_u
                bar_ok = bool(np.min(self.delta_u) <= np.max(neg_rev) and np.min(neg_rev) <= np.max(self.delta_u))
            if self.method == "neq_crooks_bar":
                return bar_ok
            k_ok = np.isnan(self.psis_k) or self.psis_k < 0.7
            return bool(bar_ok and self.ess >= 30.0 and k_ok)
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
    schedule: Literal["linear", "cosine"] = "cosine"
    seed: int = 2025
    bidirectional: bool = False
    reverse_eq_steps: int = 2000
    reverse_steps_between_frames: int = 200
    use_barostat: bool = False
    use_gpu: Optional[bool] = None
    use_hmr: bool = True
    stage2_adaptive_neq: bool = True
    stage2_neq_steps: int = 150
    stage2_ess_threshold: float = 30.0
    stage2_psis_k_threshold: float = 0.7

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
        if self.stage2_neq_steps < 1:
            raise ValueError(f"stage2_neq_steps must be >= 1, got {self.stage2_neq_steps}")


def make_switching_schedule(n_steps: int, schedule: Literal["linear", "cosine"] = "linear") -> NDArray[np.float64]:
    """Generate a monotonic switching schedule of length ``n_steps + 1`` from ``0.0`` to ``1.0``."""
    s = np.linspace(0.0, 1.0, n_steps + 1, dtype=np.float64)
    if schedule == "linear":
        return s
    elif schedule == "cosine":
        return 0.5 * (1.0 - np.cos(np.pi * s))
    else:
        raise ValueError(f"Unknown schedule: {schedule}")


def _estimate_block_size(series: NDArray[np.float64]) -> int:
    """Estimate statistical inefficiency ``g = 1 + 2 * sum rho_k`` (positive lags) for block bootstrap."""
    n = series.size
    if n < 10:
        return 1
    centered = series - np.mean(series)
    var = float(np.dot(centered, centered)) / n
    if var <= 1e-15:
        return 1
    max_lag = min(n // 4, 100)
    g = 1.0
    for lag in range(1, max_lag + 1):
        ac = float(np.dot(centered[:-lag], centered[lag:])) / ((n - lag) * var)
        if ac <= 0.0:
            break
        g += 2.0 * ac
    return max(1, min(int(np.ceil(g)), max(1, n // 4)))


def estimate_direct_reweighting(
    delta_u: NDArray[np.floating],
    temperature: float = DEFAULT_TEMP,
    n_bootstrap: int = 200,
    seed: int = 2025,
    energy_offset_kj: float = 0.0,
    method: str = "direct_exp",
    block_bootstrap: bool = False,
) -> ReweightingResult:
    """Compute one-sided EXP free energy estimate, bootstrap error, Kish ESS, and PSIS ``k_hat``.

    When ``block_bootstrap=True`` (recommended for correlated MD trajectory frames),
    uses moving-block bootstrap with block length estimated from the autocorrelation
    of ``delta_u``.
    """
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
    block_size = _estimate_block_size(arr) if block_bootstrap else 1
    if block_size <= 1 or block_size >= n:
        for i in range(n_bootstrap):
            sample = arr[rng.integers(0, n, size=n)]
            boot_dfs[i] = one_sided_exp_np(sample)
    else:
        n_blocks = int(np.ceil(n / block_size))
        max_start = n - block_size + 1
        for i in range(n_bootstrap):
            starts = rng.integers(0, max_start, size=n_blocks)
            sample = np.concatenate([arr[s : s + block_size] for s in starts])[:n]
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
    # Slice ligand atoms BEFORE upcasting to float64 to avoid copying full host trajectories
    arr = np.asarray(coords_nm)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if real_atom_idxs is not None:
        lig_coords = np.asarray(arr[:, np.asarray(real_atom_idxs, dtype=np.int32), :], dtype=np.float64)
    else:
        lig_coords = np.asarray(arr, dtype=np.float64)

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
        block_bootstrap=True,
    )


def _select_switch_frames(
    coords_nm: NDArray[np.floating],
    boxes_nm: Optional[NDArray[np.floating]],
    n_switches: int,
    n_host_atoms: int = 0,
    real_atom_idxs: Optional[NDArray[np.int32]] = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Select ``n_switches`` evenly spaced starting frames, slicing before upcasting to float64."""
    arr = np.asarray(coords_nm)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    n_avail = arr.shape[0]
    if n_switches <= n_avail:
        idxs = np.linspace(0, n_avail - 1, n_switches, dtype=np.int64)
    else:
        # Cycle evenly if user requests more switches than stored frames (different velocity seeds)
        idxs = np.arange(n_switches, dtype=np.int64) % n_avail

    if real_atom_idxs is not None:
        real_idxs = np.asarray(real_atom_idxs, dtype=np.int32)
        if n_host_atoms == 0:
            sel_coords = np.asarray(arr[idxs][:, real_idxs, :], dtype=np.float64)
        else:
            host_slice = np.asarray(arr[idxs][:, :n_host_atoms, :], dtype=np.float64)
            lig_slice = np.asarray(arr[idxs][:, real_idxs, :], dtype=np.float64)
            sel_coords = np.concatenate([host_slice, lig_slice], axis=1)
    else:
        sel_coords = np.asarray(arr[idxs], dtype=np.float64)

    if boxes_nm is None:
        sel_boxes = np.broadcast_to(np.eye(3, dtype=np.float64) * 10.0, (n_switches, 3, 3)).copy()
    else:
        b_arr = np.asarray(boxes_nm)
        if b_arr.ndim == 2:
            sel_boxes = np.broadcast_to(np.asarray(b_arr, dtype=np.float64)[None, :, :], (n_switches, 3, 3)).copy()
        else:
            sel_boxes = np.asarray(b_arr[idxs], dtype=np.float64)
    return sel_coords, sel_boxes


def _sample_maxwell_boltzmann_velocities(
    masses: NDArray[np.float64],
    temperature: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    kT = BOLTZ * float(temperature)
    sigma = np.sqrt(kT / masses)[:, None]
    return rng.normal(0.0, 1.0, size=(len(masses), 3)) * sigma


def _run_neq_switches_gpu(
    mlmm_sys: EndpointMLMMSystem,
    start_coords: NDArray[np.float64],
    start_boxes: NDArray[np.float64],
    lambdas: NDArray[np.float64],
    params: NEQSwitchingParams,
    rng: np.random.Generator,
    sample_interval: Optional[int] = None,
    sample_start_step: int = 0,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    Optional[tuple[NDArray[np.float64], NDArray[np.float64]]],
]:
    """Run Tier 1B NEQ switches natively on GPU via ``Context_f32`` + ``DLPackPotential_f32``.

    Captures the unscaled HyFF energy and unwrapped ligand coordinates directly
    from the ``DLPackPotential`` force callback inside ``Context_f32.step()``,
    eliminating duplicate HyFF evaluations and per-step host-atom downloads,
    and guaranteeing bit-exact consistency between dynamics and protocol work.
    """
    from tmd.lib import LangevinIntegrator, custom_ops
    from tmd.md.barostat.utils import get_bond_list, get_group_indices
    from tmd.potentials import HarmonicBond, make_summed_potential

    n_switches = start_coords.shape[0]
    n_steps = len(lambdas) - 1
    beta = 1.0 / (BOLTZ * float(params.temperature))
    dlams = np.diff(lambdas)
    is_switching = bool(np.any(dlams != 0.0))

    # Build GPU bound potentials once and reuse across all switches
    host_bps_gpu = [bp.to_gpu(np.float32).bound_impl for bp in mlmm_sys.host_potentials]
    lig_mm_bps_gpu = [bp.to_gpu(np.float32).bound_impl for bp in mlmm_sys.ligand_mm_potentials]
    hyff_bp_gpu = mlmm_sys.hyff_potential.bind(np.array([lambdas[0]], dtype=np.float32)).to_gpu(np.float32).bound_impl

    # Standalone float64 ligand-only MM potential (M atoms) for batched work evaluation
    lig_mm_summed_u = make_summed_potential(mlmm_sys.ligand_only_mm_potentials).to_gpu(np.float64).bound_impl
    large_box = np.eye(3, dtype=np.float64) * 100.0
    lig_idxs = mlmm_sys.ligand_idxs
    has_host = mlmm_sys.num_atoms > len(lig_idxs)

    all_bps_gpu = host_bps_gpu + lig_mm_bps_gpu + [hyff_bp_gpu]

    intg = LangevinIntegrator(
        params.temperature,
        params.dt,
        params.friction,
        mlmm_sys.masses.astype(np.float32),
        int(rng.integers(0, 2**31 - 1)),
    ).impl()

    movers = []
    if params.use_barostat and has_host:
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
            True,
            0.0,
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
        for bp_py, base_p, bp_gpu in zip(mlmm_sys.ligand_mm_potentials, mlmm_sys.ligand_mm_base_params, lig_mm_bps_gpu):
            scaled = scale_mm_intramolecular_params(bp_py.potential, base_p, mm_scale).astype(np.float32)
            bp_gpu.set_params(scaled)
        hyff_bp_gpu.set_params(np.array([lam_val], dtype=np.float32))

    try:
        for s_idx in range(n_switches):
            _set_lambda(float(lambdas[0]))
            v0 = _sample_maxwell_boltzmann_velocities(mlmm_sys.masses, params.temperature, rng).astype(np.float32)
            ctxt.set_x_t(np.ascontiguousarray(start_coords[s_idx], dtype=np.float32))
            ctxt.set_v_t(np.ascontiguousarray(v0, dtype=np.float32))
            ctxt.set_box(np.ascontiguousarray(start_boxes[s_idx], dtype=np.float32))

            step_u_hyff: list[float] = []
            step_x_lig: list[NDArray[np.float64]] = []
            step_dlams: list[float] = []
            cur_dlam_ref = [0.0]

            if is_switching:

                def _record_step(u_shifted_t: Any, x_eval_t: Any) -> None:
                    dlam_val = cur_dlam_ref[0]
                    if dlam_val != 0.0:
                        step_u_hyff.append(float(u_shifted_t[0].detach().cpu().item()))
                        step_x_lig.append(x_eval_t[0].detach().cpu().numpy().astype(np.float64))
                        step_dlams.append(dlam_val)

                mlmm_sys.hyff_step_observer["callback"] = _record_step
            else:
                mlmm_sys.hyff_step_observer["callback"] = None

            ctxt.initialize()
            for t in range(n_steps):
                dlam = float(dlams[t])
                cur_dlam_ref[0] = dlam
                if dlam != 0.0:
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

            if step_x_lig:
                x_lig_batch = np.ascontiguousarray(np.stack(step_x_lig, axis=0), dtype=np.float64)
                boxes_batch = np.broadcast_to(large_box[None, :, :], (len(step_x_lig), 3, 3)).copy()
                _, u_mm_batch = lig_mm_summed_u.execute_batch(
                    x_lig_batch, boxes_batch, compute_du_dx=False, compute_u=True
                )
                du_kj = np.asarray(step_u_hyff, dtype=np.float64) - np.asarray(u_mm_batch, dtype=np.float64)
                works[s_idx] = float(beta * np.dot(np.asarray(step_dlams, dtype=np.float64), du_kj))

            final_coords[s_idx] = np.asarray(ctxt.get_x_t(), dtype=np.float64)
            final_boxes[s_idx] = np.asarray(ctxt.get_box(), dtype=np.float64)
    finally:
        mlmm_sys.hyff_step_observer["callback"] = None

    extra_samples = (
        (np.stack(collected_lig_coords, axis=0), np.stack(collected_boxes, axis=0)) if collected_lig_coords else None
    )
    return works, final_coords, final_boxes, extra_samples


def _run_stage2_neq_switches_gpu(
    mlmm_sys: EndpointMLMMSystem,
    stage2_model: HyFFEnergyModel,
    stage2_energy_offset_kj: float,
    start_coords: NDArray[np.float64],
    start_boxes: NDArray[np.float64],
    lambdas: NDArray[np.float64],
    params: NEQSwitchingParams,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Run short ML1 -> ML2 Stage-2 NEQ switches on GPU with zero duplicate ML calls."""
    from tmd.lib import LangevinIntegrator, custom_ops
    from tmd.md.barostat.utils import get_bond_list, get_group_indices
    from tmd.potentials import HarmonicBond

    n_switches = start_coords.shape[0]
    n_steps = len(lambdas) - 1
    beta = 1.0 / (BOLTZ * float(params.temperature))
    dlams = np.diff(lambdas)
    has_host = mlmm_sys.num_atoms > len(mlmm_sys.ligand_idxs)

    s2_observer: dict[str, Any] = {}
    stage2_pot = stage2_model.make_torch_potential(
        num_atoms=mlmm_sys.num_atoms,
        mol=mlmm_sys.mol,
        atom_idxs=mlmm_sys.ligand_idxs,
        energy_offset_kj=stage2_energy_offset_kj,
        num_systems=1,
        unwrap_pbc=has_host,
        step_observer_holder=s2_observer,
    )

    host_bps_gpu = [bp.to_gpu(np.float32).bound_impl for bp in mlmm_sys.host_potentials]
    hyff1_bp_gpu = (
        mlmm_sys.hyff_potential.bind(np.array([1.0 - lambdas[0]], dtype=np.float32)).to_gpu(np.float32).bound_impl
    )
    hyff2_bp_gpu = stage2_pot.bind(np.array([lambdas[0]], dtype=np.float32)).to_gpu(np.float32).bound_impl
    all_bps_gpu = [*host_bps_gpu, hyff1_bp_gpu, hyff2_bp_gpu]

    intg = LangevinIntegrator(
        params.temperature,
        params.dt,
        params.friction,
        mlmm_sys.masses.astype(np.float32),
        int(rng.integers(0, 2**31 - 1)),
    ).impl()

    movers = []
    if params.use_barostat and has_host:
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
            True,
            0.0,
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
    try:
        for s_idx in range(n_switches):
            hyff1_bp_gpu.set_params(np.array([1.0 - lambdas[0]], dtype=np.float32))
            hyff2_bp_gpu.set_params(np.array([lambdas[0]], dtype=np.float32))
            v0 = _sample_maxwell_boltzmann_velocities(mlmm_sys.masses, params.temperature, rng).astype(np.float32)
            ctxt.set_x_t(np.ascontiguousarray(start_coords[s_idx], dtype=np.float32))
            ctxt.set_v_t(np.ascontiguousarray(v0, dtype=np.float32))
            ctxt.set_box(np.ascontiguousarray(start_boxes[s_idx], dtype=np.float32))

            u1_steps: list[float] = []
            u2_steps: list[float] = []
            step_dlams: list[float] = []
            cur_dlam_ref = [0.0]

            def _obs1(u_shifted_t: Any, _x: Any) -> None:
                if cur_dlam_ref[0] != 0.0:
                    u1_steps.append(float(u_shifted_t[0].detach().cpu().item()))
                    step_dlams.append(cur_dlam_ref[0])

            def _obs2(u_shifted_t: Any, _x: Any) -> None:
                if cur_dlam_ref[0] != 0.0:
                    u2_steps.append(float(u_shifted_t[0].detach().cpu().item()))

            mlmm_sys.hyff_step_observer["callback"] = _obs1
            s2_observer["callback"] = _obs2

            ctxt.initialize()
            for t in range(n_steps):
                dlam = float(dlams[t])
                cur_dlam_ref[0] = dlam
                if dlam != 0.0:
                    lam_next = float(lambdas[t + 1])
                    hyff1_bp_gpu.set_params(np.array([1.0 - lam_next], dtype=np.float32))
                    hyff2_bp_gpu.set_params(np.array([lam_next], dtype=np.float32))
                ctxt.step()
            ctxt.finalize()

            if step_dlams:
                du_kj = np.asarray(u2_steps, dtype=np.float64) - np.asarray(u1_steps, dtype=np.float64)
                works[s_idx] = float(beta * np.dot(np.asarray(step_dlams, dtype=np.float64), du_kj))
    finally:
        mlmm_sys.hyff_step_observer["callback"] = None
        s2_observer["callback"] = None

    return works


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
    reverse_coords_nm: Optional[NDArray[np.floating]] = None,
    reverse_boxes_nm: Optional[NDArray[np.floating]] = None,
) -> ReweightingResult:
    """Tier 1B: Nonequilibrium switching ``MM -> HyFF`` end-state correction.

    Uses TMD's GPU ``Context_f32`` + ``DLPackPotential_f32`` when compiled CUDA
    ``custom_ops`` is available (or exact CPU BAOAB Langevin otherwise).

    Supports:
      * **Unidirectional Jarzynski EXP** (default, ``bidirectional=False``)
      * **Bidirectional Crooks BAR** (``bidirectional=True``). For strictly
        unbiased Crooks BAR on multi-basin ligands, supply equilibrium samples
        at ``lambda_ml = 1`` via ``reverse_coords_nm`` / ``reverse_boxes_nm``;
        otherwise reverse switches are initialized after ``reverse_eq_steps``
        at ``lambda_ml = 1`` from forward end-frames (with a warning).
      * **Two-Stage Protocol** (``stage2_model`` provided): switches
        ``MM --(NEQ)--> hyff_model`` (e.g. ``mol-flash``/``moderato``) and
        reweights to ``stage2_model`` (e.g. ``mol-pro``).
    """
    n_host = 0 if host_config is None else int(len(host_config.masses))
    start_coords, start_boxes = _select_switch_frames(
        coords_nm,
        boxes_nm,
        neq_params.n_switches,
        n_host_atoms=n_host,
        real_atom_idxs=real_atom_idxs,
    )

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
        use_hmr=neq_params.use_hmr,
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

    def _run_stage2_neq(
        init_x: NDArray[np.float64],
        init_box: NDArray[np.float64],
        s2_model: HyFFEnergyModel,
        s2_offset: float,
    ) -> NDArray[np.float64]:
        s2_sched = make_switching_schedule(neq_params.stage2_neq_steps, neq_params.schedule)
        if use_gpu:
            return _run_stage2_neq_switches_gpu(
                mlmm_sys,
                s2_model,
                s2_offset,
                init_x,
                init_box,
                s2_sched,
                neq_params,
                rng,
            )

        s2_pot = s2_model.make_torch_potential(
            num_atoms=mlmm_sys.num_atoms,
            mol=mlmm_sys.mol,
            atom_idxs=mlmm_sys.ligand_idxs,
            energy_offset_kj=s2_offset,
            num_systems=1,
        )
        eval_host = _make_jax_potentials_u_and_grad(mlmm_sys.host_potentials) if mlmm_sys.host_potentials else None

        def _eval_ml1(x_np: NDArray[np.float64], box_np: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
            du_dx, _, u_val = mlmm_sys.hyff_potential.execute_host(
                x_np, np.array([1.0], dtype=np.float64), box_np, True, False, True
            )
            assert du_dx is not None and u_val is not None
            return float(u_val), du_dx

        def _eval_ml2(x_np: NDArray[np.float64], box_np: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
            du_dx, _, u_val = s2_pot.execute_host(x_np, np.array([1.0], dtype=np.float64), box_np, True, False, True)
            assert du_dx is not None and u_val is not None
            return float(u_val), du_dx

        w_s2, _, _ = run_neq_switches_cpu(
            _eval_ml1,
            _eval_ml2,
            mlmm_sys.masses,
            init_x,
            init_box,
            s2_sched,
            neq_params,
            rng,
            eval_host_and_grad=eval_host,
        )
        return w_s2

    def _stage2_needs_neq(s2_res: ReweightingResult) -> bool:
        if not neq_params.stage2_adaptive_neq:
            return False
        k_bad = bool(np.isfinite(s2_res.psis_k) and s2_res.psis_k >= neq_params.stage2_psis_k_threshold)
        return bool(s2_res.ess < neq_params.stage2_ess_threshold or k_bad)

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
        du_s2 = beta * (u2_kj - u1_kj)
        w_combined = w_fwd + du_s2
        res_direct_s2 = estimate_direct_reweighting(
            w_combined,
            temperature=neq_params.temperature,
            n_bootstrap=n_bootstrap,
            seed=neq_params.seed + 1,
            energy_offset_kj=stage2_energy_offset_kj,
            method="neq_two_stage_exp",
        )
        s2_diag = estimate_direct_reweighting(
            du_s2,
            temperature=neq_params.temperature,
            n_bootstrap=10,
            seed=neq_params.seed + 11,
            energy_offset_kj=stage2_energy_offset_kj,
            method="stage2_exp",
        )
        if _stage2_needs_neq(s2_diag):
            w_s2 = _run_stage2_neq(final_coords, final_boxes, stage2_model, stage2_energy_offset_kj)
            res_neq_s2 = estimate_direct_reweighting(
                w_fwd + w_s2,
                temperature=neq_params.temperature,
                n_bootstrap=n_bootstrap,
                seed=neq_params.seed + 1,
                energy_offset_kj=stage2_energy_offset_kj,
                method="neq_two_stage_neq_exp",
            )
            if res_neq_s2.ess > res_direct_s2.ess:
                return res_neq_s2
        return res_direct_s2

    if not neq_params.bidirectional:
        return estimate_direct_reweighting(
            w_fwd,
            temperature=neq_params.temperature,
            n_bootstrap=n_bootstrap,
            seed=neq_params.seed + 1,
            energy_offset_kj=energy_offset_kj,
            method="neq_jarzynski_exp",
        )

    # Bidirectional Crooks BAR: prefer caller-supplied equilibrium samples at lambda_ml = 1;
    # otherwise equilibrate forward end-frames for reverse_eq_steps (with an explicit warning).
    eq_stage2_samples: Optional[tuple[NDArray[np.float64], NDArray[np.float64]]] = None
    if reverse_coords_nm is not None:
        rev_init_x, rev_init_box = _select_switch_frames(
            reverse_coords_nm,
            reverse_boxes_nm if reverse_boxes_nm is not None else boxes_nm,
            neq_params.n_switches,
            n_host_atoms=n_host,
            real_atom_idxs=real_atom_idxs,
        )
        for i in range(rev_init_x.shape[0]):
            rev_init_x[i, n_host:, :] = unwrap_molecule_coords(
                rev_init_x[i, n_host:, :], bond_idxs, None if host_config is None else rev_init_box[i]
            )
    else:
        eq_ps = neq_params.reverse_eq_steps * neq_params.dt
        warnings.warn(
            f"Bidirectional NEQ is initializing reverse switches from forward end-frames after "
            f"{eq_ps:.2f} ps at lambda_ml=1 rather than an independent lambda_ml=1 equilibrium ensemble. "
            "Slow conformational barriers may bias BAR and underestimate uncertainty; pass "
            "`reverse_coords_nm` from an equilibrated lambda_ml=1 trajectory for strictly unbiased Crooks BAR.",
            UserWarning,
        )
        rev_init_x = final_coords.copy()
        rev_init_box = final_boxes.copy()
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
    # Stage 2 direct EXP (with automatic short Stage-2 NEQ fallback if ESS collapses!)
    if stage2_model is not None:
        if eq_stage2_samples is not None:
            raw_lig_coords, raw_boxes = eq_stage2_samples
            eq_lig_coords = np.stack(
                [
                    unwrap_molecule_coords(raw_lig_coords[i], bond_idxs, None if host_config is None else raw_boxes[i])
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
        if _stage2_needs_neq(stage2_res):
            w_s2 = _run_stage2_neq(rev_init_x, rev_init_box, stage2_model, stage2_energy_offset_kj)
            stage2_neq_res = estimate_direct_reweighting(
                w_s2,
                temperature=neq_params.temperature,
                n_bootstrap=n_bootstrap,
                seed=neq_params.seed + 4,
                energy_offset_kj=stage2_energy_offset_kj,
                method="stage2_neq_exp",
            )
            if stage2_neq_res.ess_fraction > stage2_res.ess_fraction:
                stage2_res = stage2_neq_res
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
            n_samples=stage2_res.n_samples,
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


def run_pooled_neq_endstate_correction(
    sources: Sequence[
        tuple[NDArray[np.floating], Optional[NDArray[np.floating]], Optional[Any], Optional[NDArray[np.int32]]]
    ],
    mol: Chem.Mol,
    ff: Any,
    hyff_model: HyFFEnergyModel,
    neq_params: NEQSwitchingParams = NEQSwitchingParams(),
    energy_offset_kj: Optional[float] = None,
    stage2_model: Optional[HyFFEnergyModel] = None,
    stage2_energy_offset_kj: Optional[float] = None,
    n_bootstrap: int = 200,
) -> ReweightingResult:
    """Pool Tier 1B NEQ switches across multiple incident-edge trajectories for one ``(ligand, leg)`` node.

    Distributes ``neq_params.n_switches`` evenly across all ``sources`` (each
    using its own ``host_config`` and ``real_atom_idxs``), then combines all
    forward/reverse works (and Stage-2 samples) into a single node estimator.
    """
    if not sources:
        raise ValueError("sources must be non-empty")
    if len(sources) == 1:
        c0, b0, hc0, r0 = sources[0]
        return run_neq_endstate_correction(
            coords_nm=c0,
            boxes_nm=b0,
            mol=mol,
            ff=ff,
            hyff_model=hyff_model,
            host_config=hc0,
            real_atom_idxs=r0,
            neq_params=neq_params,
            energy_offset_kj=energy_offset_kj,
            stage2_model=stage2_model,
            stage2_energy_offset_kj=stage2_energy_offset_kj,
            n_bootstrap=n_bootstrap,
        )

    if energy_offset_kj is None:
        energy_offset_kj = hyff_model.compute_reference_offset_kj(mol)
    if stage2_model is not None and stage2_energy_offset_kj is None:
        stage2_energy_offset_kj = stage2_model.compute_reference_offset_kj(mol)

    n_src = len(sources)
    base_n, rem = divmod(neq_params.n_switches, n_src)
    counts = [base_n + (1 if i < rem else 0) for i in range(n_src)]

    bond_idxs = get_mol_bond_indices(mol)
    lambdas_fwd = make_switching_schedule(neq_params.n_steps, neq_params.schedule)
    lambdas_rev = lambdas_fwd[::-1].copy()
    use_gpu = _has_cuda_custom_ops() if neq_params.use_gpu is None else neq_params.use_gpu
    kT = BOLTZ * float(neq_params.temperature)
    beta = 1.0 / kT

    if neq_params.bidirectional:
        eq_ps = neq_params.reverse_eq_steps * neq_params.dt
        warnings.warn(
            f"Bidirectional pooled NEQ is initializing reverse switches from forward end-frames after "
            f"{eq_ps:.2f} ps at lambda_ml=1 rather than an independent lambda_ml=1 equilibrium ensemble. "
            "Slow conformational barriers may bias BAR and underestimate uncertainty.",
            UserWarning,
        )

    all_w_fwd: list[NDArray[np.float64]] = []
    all_w_rev: list[NDArray[np.float64]] = []
    all_s2_lig_coords: list[NDArray[np.float64]] = []
    # Keep per-source (mlmm_sys, eq_full_coords, eq_full_boxes, rng) in case adaptive Stage-2 NEQ is needed
    s2_neq_contexts: list[tuple[EndpointMLMMSystem, NDArray[np.float64], NDArray[np.float64], np.random.Generator]] = []

    for src_idx, ((coords_nm, boxes_nm, host_config, real_atom_idxs), n_sw) in enumerate(zip(sources, counts)):
        if n_sw <= 0:
            continue
        n_host = 0 if host_config is None else int(len(host_config.masses))
        start_coords, start_boxes = _select_switch_frames(
            coords_nm, boxes_nm, n_sw, n_host_atoms=n_host, real_atom_idxs=real_atom_idxs
        )
        for i in range(start_coords.shape[0]):
            start_coords[i, n_host:, :] = unwrap_molecule_coords(
                start_coords[i, n_host:, :], bond_idxs, None if host_config is None else start_boxes[i]
            )

        mlmm_sys = build_endpoint_mlmm_system(
            mol=mol,
            ff=ff,
            hyff_model=hyff_model,
            host_config=host_config,
            energy_offset_kj=energy_offset_kj,
            use_hmr=neq_params.use_hmr,
            num_systems=1,
        )
        src_rng = np.random.default_rng(neq_params.seed + 1000 * src_idx)
        src_params = replace(neq_params, n_switches=n_sw)

        def _run_src_dir(
            init_x: NDArray[np.float64],
            init_box: NDArray[np.float64],
            sched: NDArray[np.float64],
            sample_interval: Optional[int] = None,
            sample_start_step: int = 0,
            _sys: EndpointMLMMSystem = mlmm_sys,
            _p: NEQSwitchingParams = src_params,
            _r: np.random.Generator = src_rng,
        ) -> tuple[
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            Optional[tuple[NDArray[np.float64], NDArray[np.float64]]],
        ]:
            if use_gpu:
                return _run_neq_switches_gpu(
                    _sys,
                    init_x,
                    init_box,
                    sched,
                    _p,
                    _r,
                    sample_interval=sample_interval,
                    sample_start_step=sample_start_step,
                )
            eval_u0 = _make_jax_potentials_u_and_grad(_sys.ligand_mm_potentials)
            eval_host = _make_jax_potentials_u_and_grad(_sys.host_potentials) if _sys.host_potentials else None

            def _eval_u1(x_np: NDArray[np.float64], box_np: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
                du_dx, _, u_val = _sys.hyff_potential.execute_host(
                    x_np, np.array([1.0], dtype=np.float64), box_np, True, False, True
                )
                assert du_dx is not None and u_val is not None
                return float(u_val), du_dx

            w_out, fc_out, fb_out = run_neq_switches_cpu(
                eval_u0, _eval_u1, _sys.masses, init_x, init_box, sched, _p, _r, eval_host_and_grad=eval_host
            )
            return w_out, fc_out, fb_out, None

        w_f, fc, fb, _ = _run_src_dir(start_coords, start_boxes, lambdas_fwd)
        all_w_fwd.append(w_f)

        if not neq_params.bidirectional:
            if stage2_model is not None:
                all_s2_lig_coords.append(
                    np.stack(
                        [
                            unwrap_molecule_coords(fc[i, n_host:, :], bond_idxs, None if host_config is None else fb[i])
                            for i in range(fc.shape[0])
                        ],
                        axis=0,
                    )
                )
                s2_neq_contexts.append((mlmm_sys, fc, fb, src_rng))
            continue

        rev_x, rev_box = fc.copy(), fb.copy()
        eq_samples: Optional[tuple[NDArray[np.float64], NDArray[np.float64]]] = None
        if neq_params.reverse_eq_steps > 0:
            const_one = np.ones(neq_params.reverse_eq_steps + 1, dtype=np.float64)
            sample_every = neq_params.reverse_steps_between_frames if stage2_model is not None else None
            sample_from = neq_params.reverse_eq_steps // 2
            _, rev_x, rev_box, eq_samples = _run_src_dir(
                rev_x, rev_box, const_one, sample_interval=sample_every, sample_start_step=sample_from
            )

        w_r, _, _, _ = _run_src_dir(rev_x, rev_box, lambdas_rev)
        all_w_rev.append(w_r)

        if stage2_model is not None:
            if eq_samples is not None:
                raw_lig, raw_b = eq_samples
                all_s2_lig_coords.append(
                    np.stack(
                        [
                            unwrap_molecule_coords(raw_lig[i], bond_idxs, None if host_config is None else raw_b[i])
                            for i in range(raw_lig.shape[0])
                        ],
                        axis=0,
                    )
                )
            else:
                all_s2_lig_coords.append(
                    np.stack(
                        [
                            unwrap_molecule_coords(
                                rev_x[i, n_host:, :], bond_idxs, None if host_config is None else rev_box[i]
                            )
                            for i in range(rev_x.shape[0])
                        ],
                        axis=0,
                    )
                )
            s2_neq_contexts.append((mlmm_sys, rev_x, rev_box, src_rng))

    w_fwd = np.concatenate(all_w_fwd, axis=0)

    def _run_pooled_stage2_neq(s2_model: HyFFEnergyModel, s2_offset: float) -> NDArray[np.float64]:
        s2_sched = make_switching_schedule(neq_params.stage2_neq_steps, neq_params.schedule)
        chunks: list[NDArray[np.float64]] = []
        for mlmm_sys_i, x_i, b_i, rng_i in s2_neq_contexts:
            if use_gpu:
                chunks.append(
                    _run_stage2_neq_switches_gpu(mlmm_sys_i, s2_model, s2_offset, x_i, b_i, s2_sched, neq_params, rng_i)
                )
            else:
                s2_pot = s2_model.make_torch_potential(
                    num_atoms=mlmm_sys_i.num_atoms,
                    mol=mlmm_sys_i.mol,
                    atom_idxs=mlmm_sys_i.ligand_idxs,
                    energy_offset_kj=s2_offset,
                    num_systems=1,
                )
                eval_host = (
                    _make_jax_potentials_u_and_grad(mlmm_sys_i.host_potentials) if mlmm_sys_i.host_potentials else None
                )

                def _eval_ml1(x_np: NDArray[np.float64], box_np: NDArray[np.float64], _sys=mlmm_sys_i):
                    du_dx, _, u_val = _sys.hyff_potential.execute_host(
                        x_np, np.array([1.0], dtype=np.float64), box_np, True, False, True
                    )
                    assert du_dx is not None and u_val is not None
                    return float(u_val), du_dx

                def _eval_ml2(x_np: NDArray[np.float64], box_np: NDArray[np.float64], _pot=s2_pot):
                    du_dx, _, u_val = _pot.execute_host(
                        x_np, np.array([1.0], dtype=np.float64), box_np, True, False, True
                    )
                    assert du_dx is not None and u_val is not None
                    return float(u_val), du_dx

                w_s2_i, _, _ = run_neq_switches_cpu(
                    _eval_ml1, _eval_ml2, mlmm_sys_i.masses, x_i, b_i, s2_sched, neq_params, rng_i, eval_host
                )
                chunks.append(w_s2_i)
        return np.concatenate(chunks, axis=0)

    def _s2_needs_neq(s2_res: ReweightingResult) -> bool:
        if not neq_params.stage2_adaptive_neq:
            return False
        k_bad = bool(np.isfinite(s2_res.psis_k) and s2_res.psis_k >= neq_params.stage2_psis_k_threshold)
        return bool(s2_res.ess < neq_params.stage2_ess_threshold or k_bad)

    if not neq_params.bidirectional:
        if stage2_model is not None:
            assert stage2_energy_offset_kj is not None
            pooled_lig = np.concatenate(all_s2_lig_coords, axis=0)
            u1_kj = hyff_model.evaluate_batch_kj(pooled_lig, mol, energy_offset_kj=energy_offset_kj)
            u2_kj = stage2_model.evaluate_batch_kj(pooled_lig, mol, energy_offset_kj=stage2_energy_offset_kj)
            du_s2 = beta * (u2_kj - u1_kj)
            res_direct = estimate_direct_reweighting(
                w_fwd + du_s2,
                temperature=neq_params.temperature,
                n_bootstrap=n_bootstrap,
                seed=neq_params.seed + 1,
                energy_offset_kj=stage2_energy_offset_kj,
                method="neq_two_stage_exp",
            )
            s2_diag = estimate_direct_reweighting(
                du_s2,
                temperature=neq_params.temperature,
                n_bootstrap=10,
                seed=neq_params.seed + 11,
                energy_offset_kj=stage2_energy_offset_kj,
                method="stage2_exp",
            )
            if _s2_needs_neq(s2_diag):
                w_s2 = _run_pooled_stage2_neq(stage2_model, stage2_energy_offset_kj)
                res_neq = estimate_direct_reweighting(
                    w_fwd + w_s2,
                    temperature=neq_params.temperature,
                    n_bootstrap=n_bootstrap,
                    seed=neq_params.seed + 1,
                    energy_offset_kj=stage2_energy_offset_kj,
                    method="neq_two_stage_neq_exp",
                )
                if res_neq.ess > res_direct.ess:
                    return res_neq
            return res_direct
        return estimate_direct_reweighting(
            w_fwd,
            temperature=neq_params.temperature,
            n_bootstrap=n_bootstrap,
            seed=neq_params.seed + 1,
            energy_offset_kj=energy_offset_kj,
            method="neq_jarzynski_exp",
        )

    w_rev = np.concatenate(all_w_rev, axis=0)
    df_bar, df_bar_err = solve_bar_np(w_fwd, w_rev)
    boot_rng = np.random.default_rng(neq_params.seed + 2)
    boot_dfs = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        wf_b = w_fwd[boot_rng.integers(0, len(w_fwd), size=len(w_fwd))]
        wr_b = w_rev[boot_rng.integers(0, len(w_rev), size=len(w_rev))]
        boot_dfs[i], _ = solve_bar_np(wf_b, wr_b)
    boot_err = float(np.std(boot_dfs, ddof=1)) if n_bootstrap > 1 else 0.0
    stage1_dG_kj = df_bar * kT
    stage1_err_kj = max(df_bar_err if np.isfinite(df_bar_err) else 0.0, boot_err) * kT

    if stage2_model is not None:
        assert stage2_energy_offset_kj is not None
        pooled_lig = np.concatenate(all_s2_lig_coords, axis=0)
        u1_kj = hyff_model.evaluate_batch_kj(pooled_lig, mol, energy_offset_kj=energy_offset_kj)
        u2_kj = stage2_model.evaluate_batch_kj(pooled_lig, mol, energy_offset_kj=stage2_energy_offset_kj)
        stage2_res = estimate_direct_reweighting(
            beta * (u2_kj - u1_kj),
            temperature=neq_params.temperature,
            n_bootstrap=n_bootstrap,
            seed=neq_params.seed + 3,
            energy_offset_kj=stage2_energy_offset_kj,
            method="stage2_exp",
        )
        if _s2_needs_neq(stage2_res):
            w_s2 = _run_pooled_stage2_neq(stage2_model, stage2_energy_offset_kj)
            stage2_neq_res = estimate_direct_reweighting(
                w_s2,
                temperature=neq_params.temperature,
                n_bootstrap=n_bootstrap,
                seed=neq_params.seed + 4,
                energy_offset_kj=stage2_energy_offset_kj,
                method="stage2_neq_exp",
            )
            if stage2_neq_res.ess_fraction > stage2_res.ess_fraction:
                stage2_res = stage2_neq_res
        return ReweightingResult(
            dG_kj=stage1_dG_kj + stage2_res.dG_kj,
            dG_err_kj=float(np.hypot(stage1_err_kj, stage2_res.dG_err_kj)),
            ess=stage2_res.ess,
            ess_fraction=stage2_res.ess_fraction,
            psis_k=stage2_res.psis_k,
            delta_u_std=float(np.std(w_fwd)),
            n_samples=stage2_res.n_samples,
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
        return all(ep.is_reliable for ep in (self.solvent_a, self.solvent_b, self.complex_a, self.complex_b))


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

    # Guard against constrained production MD (dt > 2.5 fs uses rigid X-H constraints in TMD)
    md_params_path = edge_path / "md_params.pkl"
    if md_params_path.is_file():
        with open(md_params_path, "rb") as fh:
            md_params = pickle.load(fh)
        if getattr(md_params, "dt", 0.0) > 2.5e-3:
            raise ValueError(
                f"Edge {edge_path} was simulated with constrained X-H bonds (dt={md_params.dt * 1e3:.2f} fs > 2.5 fs), "
                "which is incompatible with unconstrained HyFF end-state reweighting/NEQ."
            )

    # Ensure NEQ temperature matches the requested temperature parameter
    if not np.isclose(neq_params.temperature, temperature):
        neq_params = replace(neq_params, temperature=temperature)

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
        if leg_name != "vacuum":
            if not host_config_path.is_file():
                raise FileNotFoundError(
                    f"Missing required host_config.pkl for non-vacuum leg {leg_name!r} at {host_config_path}"
                )
            with open(host_config_path, "rb") as fh:
                host_config = pickle.load(fh)
        elif host_config_path.is_file():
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
