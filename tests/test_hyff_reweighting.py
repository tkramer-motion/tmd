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

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

torch = pytest.importorskip("torch")

from tmd.constants import BOLTZ, DEFAULT_TEMP
from tmd.fe.hyff import (
    EV_TO_KJ_MOL,
    NM_TO_ANGSTROM,
    HyFFEnergyModel,
    get_mol_bond_indices,
    get_mol_electronic_state,
    unwrap_molecule_coords,
)
from tmd.fe.hyff_reweighting import (
    NEQSwitchingParams,
    ReweightingResult,
    combine_rbfe_hyff_corrections,
    compute_kish_ess,
    compute_psis_k,
    estimate_direct_reweighting,
    make_switching_schedule,
    one_sided_exp_np,
    run_neq_switches_cpu,
    solve_bar_np,
)
from tmd.potentials.torch_potential import TorchPotential


def _embed_smiles(smiles: str) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    return mol


@pytest.mark.nocuda
def test_electronic_state_extraction():
    ethane = _embed_smiles("CC")
    z, q, mult = get_mol_electronic_state(ethane)
    assert len(z) == 8
    assert sorted(z.tolist()) == [1, 1, 1, 1, 1, 1, 6, 6]
    assert q == 0
    assert mult == 1

    acetate = _embed_smiles("CC(=O)[O-]")
    _, q_ac, mult_ac = get_mol_electronic_state(acetate)
    assert q_ac == -1
    assert mult_ac == 1

    methyl_rad = Chem.AddHs(Chem.MolFromSmiles("[CH3]"))
    _, q_rad, mult_rad = get_mol_electronic_state(methyl_rad)
    assert q_rad == 0
    assert mult_rad == 2


@pytest.mark.nocuda
def test_unwrap_molecule_coords_across_pbc():
    mol = _embed_smiles("CCO")
    conf = mol.GetConformer(0)
    coords_nm = np.asarray(conf.GetPositions(), dtype=np.float64) * 0.1
    bonds = get_mol_bond_indices(mol)
    box_nm = np.diag([3.0, 3.0, 3.0])

    # Artificially split half the atoms across periodic boundaries
    wrapped = coords_nm.copy()
    wrapped[1::2, 0] += 3.0
    wrapped[2::3, 1] -= 3.0

    unwrapped = unwrap_molecule_coords(wrapped, bonds, box_nm)

    # All covalent bond lengths must match the original intact molecule
    orig_dists = np.linalg.norm(coords_nm[bonds[:, 0]] - coords_nm[bonds[:, 1]], axis=-1)
    unwrapped_dists = np.linalg.norm(unwrapped[bonds[:, 0]] - unwrapped[bonds[:, 1]], axis=-1)
    np.testing.assert_allclose(unwrapped_dists, orig_dists, rtol=1e-12, atol=1e-12)


@pytest.mark.nocuda
def test_hyff_energy_model_units_offset_and_lambda_scaling():
    mol = _embed_smiles("C")  # methane, 5 atoms
    k_ev_per_ang2 = 1.5
    base_e_ev = -40.0

    def _mock_hyff_ev(pos_ang, z, charge, mult):
        assert charge == 0 and mult == 1
        return base_e_ev + 0.5 * k_ev_per_ang2 * torch.sum(pos_ang**2, dim=(-1, -2))

    model = HyFFEnergyModel.from_torch_fn(_mock_hyff_ev, name="mock_hyff", device="cpu")
    offset_kj = model.compute_reference_offset_kj(mol)

    conf_nm = np.asarray(mol.GetConformer(0).GetPositions(), dtype=np.float64) * 0.1
    # Shifted energy at reference coords must be 0.0 kJ/mol
    u_ref = model.evaluate_batch_kj(conf_nm[None, :, :], mol, energy_offset_kj=offset_kj)
    np.testing.assert_allclose(u_ref, [0.0], atol=1e-10)

    # Wrap in TorchPotential inside a larger 12-atom host+guest system
    lig_idxs = np.arange(7, 12, dtype=np.int32)
    pot = model.make_torch_potential(num_atoms=12, mol=mol, atom_idxs=lig_idxs, energy_offset_kj=offset_kj)

    full_coords = np.zeros((12, 3), dtype=np.float64)
    full_coords[lig_idxs] = conf_nm + np.array([0.05, -0.02, 0.03])
    box = np.eye(3) * 5.0
    lam = 0.6

    du_dx, du_dp, u_val = pot.execute_host(
        full_coords, np.array([lam]), box, compute_du_dx=True, compute_du_dp=True, compute_u=True
    )
    assert du_dx is not None and du_dp is not None and u_val is not None

    # Verify exact analytical energy, forces, and dU/dlambda
    pos_ang = full_coords[lig_idxs] * NM_TO_ANGSTROM
    expected_unscaled_kj = (base_e_ev + 0.5 * k_ev_per_ang2 * np.sum(pos_ang**2)) * EV_TO_KJ_MOL - offset_kj
    expected_du_dx_lig = lam * (k_ev_per_ang2 * pos_ang) * (EV_TO_KJ_MOL * NM_TO_ANGSTROM)

    np.testing.assert_allclose(u_val, lam * expected_unscaled_kj, rtol=1e-11)
    np.testing.assert_allclose(du_dp, [expected_unscaled_kj], rtol=1e-11)
    np.testing.assert_allclose(du_dx[lig_idxs], expected_du_dx_lig, rtol=1e-11)
    np.testing.assert_array_equal(du_dx[:7], 0.0)


@pytest.mark.nocuda
def test_ess_psis_k_and_bar_diagnostics():
    rng = np.random.default_rng(101)

    # Constant delta_u -> ESS == N, psis_k == 0
    const_du = np.full(500, 3.25)
    np.testing.assert_allclose(compute_kish_ess(const_du), 500.0, rtol=1e-12)
    np.testing.assert_allclose(compute_psis_k(const_du), 0.0, atol=1e-12)
    np.testing.assert_allclose(one_sided_exp_np(const_du), 3.25, rtol=1e-12)

    # Well-overlapped Gaussian (sigma = 0.8 kT) -> high ESS, psis_k < 0.5
    good_du = rng.normal(loc=2.0, scale=0.8, size=2000)
    res_good = estimate_direct_reweighting(good_du, temperature=DEFAULT_TEMP, n_bootstrap=50, seed=1)
    assert res_good.ess > 500.0
    assert res_good.psis_k < 0.5
    assert res_good.is_reliable

    # Collapsed overlap (sigma = 8.0 kT) -> tiny ESS, unreliable
    bad_du = rng.normal(loc=0.0, scale=8.0, size=2000)
    res_bad = estimate_direct_reweighting(bad_du, temperature=DEFAULT_TEMP, n_bootstrap=50, seed=1)
    assert res_bad.ess < 15.0
    assert not res_bad.is_reliable

    # BAR on Crooks-conjugate Gaussian work distributions:
    # W_F ~ N(df_true + 0.5 * sigma^2, sigma^2), W_R ~ N(-df_true + 0.5 * sigma^2, sigma^2)
    df_true = 4.2
    sigma = 2.0
    w_f = rng.normal(loc=df_true + 0.5 * sigma**2, scale=sigma, size=4000)
    w_r = rng.normal(loc=-df_true + 0.5 * sigma**2, scale=sigma, size=4000)
    df_bar, df_err = solve_bar_np(w_f, w_r)
    assert abs(df_bar - df_true) < 3.0 * df_err
    assert df_err < 0.1


@pytest.mark.nocuda
def test_tier1b_neq_switching_and_two_stage_exact_harmonic_free_energy():
    """Physics validation of Tier 1B NEQ (Jarzynski EXP, Crooks BAR, and Two-Stage)
    using TorchPotential (DLPack) on an analytically solvable 3D harmonic oscillator.

    U_0(x) = 0.5 * k0 * ||x||^2
    U_1(x) = C1 + 0.5 * k1 * ||x - x1||^2
    U_2(x) = C2 + 0.5 * k2 * ||x - x2||^2

    Exact free energy difference:
        dF(0 -> j) = C_j + (3 * M / 2) * kT * ln(k_j / k0)
    """
    temperature = DEFAULT_TEMP
    kT = BOLTZ * temperature
    beta = 1.0 / kT
    n_atoms = 3
    masses = np.full(n_atoms, 12.0, dtype=np.float64)

    k0 = 500.0  # kJ/mol/nm^2
    k1 = 2000.0  # 4x stiffer (fast HyFF proxy)
    k2 = 2200.0  # slightly stiffer (accurate Stage-2 HyFF proxy)
    c1 = 6.5  # kJ/mol
    c2 = 8.2  # kJ/mol
    x1_shift = np.array([[0.12, -0.08, 0.06], [-0.10, 0.09, -0.05], [0.04, 0.11, -0.09]])
    x2_shift = x1_shift + np.array([[0.005, -0.003, 0.002], [-0.004, 0.002, 0.003], [0.001, -0.002, 0.004]])

    dG_01_exact = c1 + 1.5 * n_atoms * kT * np.log(k1 / k0)
    dG_02_exact = c2 + 1.5 * n_atoms * kT * np.log(k2 / k0)

    # Exact equilibrium samples from State 0: x_i ~ N(0, kT / k0)
    rng = np.random.default_rng(2026)
    n_switches = 160
    start_coords = rng.normal(0.0, np.sqrt(kT / k0), size=(n_switches, n_atoms, 3))
    start_boxes = np.broadcast_to(np.eye(3) * 10.0, (n_switches, 3, 3)).copy()

    # Verify Tier 1A direct one-step EXP suffers severe ESS collapse on this large shift
    u0_direct = 0.5 * k0 * np.sum(start_coords**2, axis=(1, 2))
    u1_direct = c1 + 0.5 * k1 * np.sum((start_coords - x1_shift[None, :, :]) ** 2, axis=(1, 2))
    tier1a_res = estimate_direct_reweighting(beta * (u1_direct - u0_direct), temperature=temperature, n_bootstrap=50)
    assert tier1a_res.ess < 15.0  # direct reweighting fails due to poor overlap!

    # Build State 1 as a TorchPotential (exercising the DLPack callback!)
    x1_t = torch.as_tensor(x1_shift, dtype=torch.float64)

    def _u1_torch(x_nm, params, box_nm):
        scale = params[0] if (params is not None and params.numel() > 0) else 1.0
        return scale * (c1 + 0.5 * k1 * torch.sum((x_nm - x1_t) ** 2, dim=(-1, -2)))

    u1_pot = TorchPotential(num_atoms=n_atoms, energy_fn=_u1_torch)

    def _eval_u0(x, box):
        return float(0.5 * k0 * np.sum(x**2)), k0 * x

    def _eval_u1(x, box):
        du_dx, _, u = u1_pot.execute_host(x, np.array([1.0]), box, compute_du_dx=True, compute_du_dp=False, compute_u=True)
        assert du_dx is not None and u is not None
        return float(u), du_dx

    neq_params = NEQSwitchingParams(
        n_switches=n_switches,
        n_steps=250,
        dt=1.0e-2,
        friction=5.0,
        temperature=temperature,
        schedule="linear",
        seed=99,
    )
    lambdas_fwd = make_switching_schedule(neq_params.n_steps, neq_params.schedule)

    # Forward NEQ switches (0 -> 1)
    w_fwd, final_coords, _ = run_neq_switches_cpu(
        _eval_u0, _eval_u1, masses, start_coords, start_boxes, lambdas_fwd, neq_params, np.random.default_rng(11)
    )
    jarz_res = estimate_direct_reweighting(w_fwd, temperature=temperature, n_bootstrap=100, seed=12, method="neq_jarzynski_exp")
    assert jarz_res.ess > 5.0 * tier1a_res.ess  # NEQ dramatically improves ESS over direct EXP
    assert abs(jarz_res.dG_kj - dG_01_exact) < max(3.0 * jarz_res.dG_err_kj, 1.0)

    # Reverse NEQ switches (1 -> 0) from exact State 1 equilibrium samples -> Crooks BAR
    start_coords_1 = x1_shift[None, :, :] + rng.normal(0.0, np.sqrt(kT / k1), size=(n_switches, n_atoms, 3))
    w_rev, _, _ = run_neq_switches_cpu(
        _eval_u0, _eval_u1, masses, start_coords_1, start_boxes, lambdas_fwd[::-1], neq_params, np.random.default_rng(13)
    )
    df_bar, df_bar_err = solve_bar_np(w_fwd, w_rev)
    dG_bar_kj = df_bar * kT
    dG_bar_err_kj = df_bar_err * kT
    assert abs(dG_bar_kj - dG_01_exact) < max(3.0 * dG_bar_err_kj, 0.5)

    # Two-stage NEQ (0 --NEQ--> 1 --EXP--> 2): exact path-ensemble identity
    u1_end = c1 + 0.5 * k1 * np.sum((final_coords - x1_shift[None, :, :]) ** 2, axis=(1, 2))
    u2_end = c2 + 0.5 * k2 * np.sum((final_coords - x2_shift[None, :, :]) ** 2, axis=(1, 2))
    w_02 = w_fwd + beta * (u2_end - u1_end)
    two_stage_res = estimate_direct_reweighting(
        w_02, temperature=temperature, n_bootstrap=100, seed=14, method="neq_two_stage_exp"
    )
    assert two_stage_res.ess > 3.0 * tier1a_res.ess
    assert abs(two_stage_res.dG_kj - dG_02_exact) < max(3.0 * two_stage_res.dG_err_kj, 1.0)


@pytest.mark.nocuda
def test_combine_rbfe_hyff_corrections_offset_invariance():
    def _ep(dG_true_kj: float, offset_kj: float, err_kj: float = 0.2) -> ReweightingResult:
        return ReweightingResult(
            dG_kj=dG_true_kj - offset_kj,
            dG_err_kj=err_kj,
            ess=100.0,
            ess_fraction=0.5,
            psis_k=0.2,
            delta_u_std=1.0,
            n_samples=200,
            energy_offset_kj=offset_kj,
            method="neq_crooks_bar",
            delta_u=np.zeros(200),
        )

    # True unshifted endpoint corrections:
    # A: comp=-10.0, solv=-12.0 -> corr_A = +2.0
    # B: comp=-15.0, solv=-14.0 -> corr_B = -1.0
    # ddG_corr = corr_B - corr_A = -3.0 kJ/mol
    # Even with wildly different large quantum offsets (-1e6 kJ/mol), ddG_corr must be exact!
    res = combine_rbfe_hyff_corrections(
        dG_mm_solvent_kj=5.0,
        dG_mm_solvent_err_kj=0.3,
        dG_mm_complex_kj=1.0,
        dG_mm_complex_err_kj=0.4,
        solvent_a=_ep(-12.0, offset_kj=-1_234_567.8),
        solvent_b=_ep(-14.0, offset_kj=-2_345_678.9),
        complex_a=_ep(-10.0, offset_kj=-1_234_000.0),
        complex_b=_ep(-15.0, offset_kj=-2_345_000.0),
    )

    np.testing.assert_allclose(res.ddG_mm_kj, -4.0, atol=1e-10)
    np.testing.assert_allclose(res.ddG_corr_kj, -3.0, atol=1e-9)
    np.testing.assert_allclose(res.ddG_hyff_kj, -7.0, atol=1e-9)
    assert res.all_endpoints_reliable


def test_solvated_gpu_tier1a_and_tier1b_exact_identity():
    """End-to-end GPU solvated test: when ML == MM_intra + C, both Tier 1A and
    Tier 1B (Bidirectional NEQ + Crooks BAR + MonteCarloBarostat + DLPackPotential_f32)
    must recover exact dG == C with ESS == N."""
    from dataclasses import replace

    from tmd.fe.hyff import (
        ANGSTROM_TO_NM,
        EV_PER_ANGSTROM_TO_KJ_MOL_PER_NM,
        build_ligand_intramolecular_mm_potentials,
    )
    from tmd.fe.hyff_reweighting import (
        _has_cuda_custom_ops,
        reweight_endstate_frames,
        run_neq_endstate_correction,
    )

    if not _has_cuda_custom_ops() or not torch.cuda.is_available():
        pytest.skip("Requires Linux CUDA build of custom_ops and a CUDA-enabled PyTorch GPU")

    from tmd.fe.utils import get_romol_conf
    from tmd.ff import Forcefield
    from tmd.md import builders, minimizer
    from tmd.potentials import make_summed_potential

    mol = _embed_smiles("CCO")
    ff = Forcefield.load_from_file("smirnoff_2_0_0_sc.py")
    host_config = builders.build_water_system(3.0, ff.water_ff, mols=[mol], box_margin=0.1)
    conf_eq, box_eq = minimizer.pre_equilibrate_host([mol], host_config, ff, equilibration_steps=300, seed=42)
    host_config = replace(host_config, conf=conf_eq, box=box_eq)

    lig_conf = get_romol_conf(mol)
    full_x0 = np.concatenate([host_config.conf, lig_conf], axis=0)
    n_host = len(host_config.masses)
    real_lig_idxs = np.arange(n_host, n_host + mol.GetNumAtoms(), dtype=np.int32)

    lig_mm_bps = build_ligand_intramolecular_mm_potentials(mol, ff)
    summed_mm_f64 = make_summed_potential(lig_mm_bps).to_gpu(np.float64).bound_impl
    large_box = np.eye(3, dtype=np.float64) * 100.0
    shift_kj = 4.184

    class _ExactMMPlusConstantBackend:
        def energy_and_forces_ev(self, pos_ang, z, total_charge, multiplicity, compute_forces=True):
            x_nm = pos_ang.detach().cpu().numpy().astype(np.float64) * ANGSTROM_TO_NM
            boxes_b = np.broadcast_to(large_box[None, :, :], (x_nm.shape[0], 3, 3)).copy()
            du_dx, u = summed_mm_f64.execute_batch(x_nm, boxes_b, compute_du_dx=compute_forces, compute_u=True)
            e_ev = torch.as_tensor((u + shift_kj) / EV_TO_KJ_MOL, dtype=torch.float64, device=pos_ang.device)
            forces_ev = (
                torch.as_tensor(-du_dx / EV_PER_ANGSTROM_TO_KJ_MOL_PER_NM, dtype=pos_ang.dtype, device=pos_ang.device)
                if compute_forces
                else None
            )
            return e_ev, forces_ev

    ml_model = HyFFEnergyModel(_ExactMMPlusConstantBackend(), name="exact_mm_plus_1kcal", device="cuda")
    frames = np.broadcast_to(full_x0[None, :, :], (4, full_x0.shape[0], 3)).copy()
    boxes = np.broadcast_to(host_config.box[None, :, :], (4, 3, 3)).copy()

    res_1a = reweight_endstate_frames(
        frames, boxes, mol, ff, ml_model, real_atom_idxs=real_lig_idxs, energy_offset_kj=0.0, use_gpu=True
    )
    np.testing.assert_allclose(res_1a.dG_kj, shift_kj, atol=1e-5)
    np.testing.assert_allclose(res_1a.ess, 4.0, atol=1e-5)

    neq_p = NEQSwitchingParams(
        n_switches=4, n_steps=30, dt=1e-3, use_barostat=True, bidirectional=True, reverse_eq_steps=15, use_gpu=True
    )
    res_1b = run_neq_endstate_correction(
        frames,
        boxes,
        mol,
        ff,
        ml_model,
        host_config=host_config,
        real_atom_idxs=real_lig_idxs,
        neq_params=neq_p,
        energy_offset_kj=0.0,
    )
    assert res_1b.method == "neq_crooks_bar"
    np.testing.assert_allclose(res_1b.dG_kj, shift_kj, atol=1e-4)
    np.testing.assert_allclose(res_1b.ess, 4.0, atol=1e-4)
