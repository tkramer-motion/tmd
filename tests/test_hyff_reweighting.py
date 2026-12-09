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
from rdkit.Chem import rdDistGeom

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
    rdDistGeom.EmbedMolecule(mol, randomSeed=42)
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
        du_dx, _, u = u1_pot.execute_host(
            x, np.array([1.0]), box, compute_du_dx=True, compute_du_dp=False, compute_u=True
        )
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
    jarz_res = estimate_direct_reweighting(
        w_fwd, temperature=temperature, n_bootstrap=100, seed=12, method="neq_jarzynski_exp"
    )
    assert jarz_res.ess > 5.0 * tier1a_res.ess  # NEQ dramatically improves ESS over direct EXP
    assert abs(jarz_res.dG_kj - dG_01_exact) < max(3.0 * jarz_res.dG_err_kj, 1.0)

    # Reverse NEQ switches (1 -> 0) from exact State 1 equilibrium samples -> Crooks BAR
    start_coords_1 = x1_shift[None, :, :] + rng.normal(0.0, np.sqrt(kT / k1), size=(n_switches, n_atoms, 3))
    w_rev, _, _ = run_neq_switches_cpu(
        _eval_u0,
        _eval_u1,
        masses,
        start_coords_1,
        start_boxes,
        lambdas_fwd[::-1],
        neq_params,
        np.random.default_rng(13),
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

    neq_p = NEQSwitchingParams(n_switches=4, n_steps=30, dt=1e-3, use_barostat=True, bidirectional=True, use_gpu=True)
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
        reverse_coords_nm=frames,
        reverse_boxes_nm=boxes,
    )
    assert res_1b.method == "neq_crooks_bar"
    np.testing.assert_allclose(res_1b.dG_kj, shift_kj, atol=1e-4)
    np.testing.assert_allclose(res_1b.ess, 4.0, atol=1e-4)


@pytest.mark.nocuda
def test_is_reliable_checks_stage2_ess_and_bar_overlap():
    # Two-stage BAR must check Stage 2 ESS and psis_k even when error is tiny
    low_ess_two_stage = ReweightingResult(
        dG_kj=1.0,
        dG_err_kj=0.1,
        ess=3.0,
        ess_fraction=0.03,
        psis_k=0.4,
        delta_u_std=4.0,
        n_samples=100,
        energy_offset_kj=0.0,
        method="neq_crooks_bar_two_stage",
        delta_u=np.linspace(-1.0, 1.0, 50),
        reverse_delta_u=np.linspace(-1.0, 1.0, 50),
    )
    assert not low_ess_two_stage.is_reliable

    high_k_two_stage = ReweightingResult(
        dG_kj=1.0,
        dG_err_kj=0.1,
        ess=60.0,
        ess_fraction=0.60,
        psis_k=0.85,
        delta_u_std=1.0,
        n_samples=100,
        energy_offset_kj=0.0,
        method="neq_crooks_bar_two_stage",
        delta_u=np.linspace(-1.0, 1.0, 50),
        reverse_delta_u=np.linspace(-1.0, 1.0, 50),
    )
    assert not high_k_two_stage.is_reliable

    good_two_stage = ReweightingResult(
        dG_kj=1.0,
        dG_err_kj=0.5,
        ess=60.0,
        ess_fraction=0.60,
        psis_k=0.3,
        delta_u_std=0.8,
        n_samples=100,
        energy_offset_kj=0.0,
        method="neq_crooks_bar_two_stage",
        delta_u=np.linspace(-1.0, 1.0, 50),
        reverse_delta_u=np.linspace(-1.0, 1.0, 50),
    )
    assert good_two_stage.is_reliable

    # Single-stage BAR with completely disjoint w_fwd and -w_rev must be flagged unreliable
    disjoint_bar = ReweightingResult(
        dG_kj=0.0,
        dG_err_kj=0.2,
        ess=50.0,
        ess_fraction=1.0,
        psis_k=0.0,
        delta_u_std=1.0,
        n_samples=50,
        energy_offset_kj=0.0,
        method="neq_crooks_bar",
        delta_u=np.linspace(100.0, 105.0, 50),
        reverse_delta_u=np.linspace(100.0, 105.0, 50),
    )
    assert not disjoint_bar.is_reliable


@pytest.mark.nocuda
def test_bidirectional_neq_warns_without_reverse_equilibrium_and_accepts_explicit_reverse():
    import warnings

    from tmd.fe.hyff_reweighting import run_neq_endstate_correction
    from tmd.ff import Forcefield

    mol = _embed_smiles("C")
    ff = Forcefield.load_from_file("smirnoff_2_0_0_sc.py")
    conf_nm = np.asarray(mol.GetConformer(0).GetPositions(), dtype=np.float64) * 0.1
    frames = np.broadcast_to(conf_nm[None, :, :], (4, mol.GetNumAtoms(), 3)).copy()

    def _mock_ev(pos_ang, z, charge, mult):
        return 0.05 * torch.sum(pos_ang**2, dim=(-1, -2))

    model = HyFFEnergyModel.from_torch_fn(_mock_ev, name="mock_bidir", device="cpu")
    neq_p = NEQSwitchingParams(n_switches=2, n_steps=4, dt=1e-3, bidirectional=True, reverse_eq_steps=2, use_gpu=False)

    with pytest.warns(UserWarning, match="reverse_coords_nm"):
        res_approx = run_neq_endstate_correction(
            frames, None, mol, ff, model, host_config=None, neq_params=neq_p, energy_offset_kj=0.0
        )
    assert res_approx.method == "neq_crooks_bar"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_exact_rev = run_neq_endstate_correction(
            frames,
            None,
            mol,
            ff,
            model,
            host_config=None,
            neq_params=neq_p,
            energy_offset_kj=0.0,
            reverse_coords_nm=frames,
        )
    assert res_exact_rev.method == "neq_crooks_bar"
    assert not any("reverse_coords_nm" in str(w.message) for w in caught)


@pytest.mark.nocuda
def test_hyff_backend_falls_back_on_compiled_engine_limit():
    from tmd.fe.hyff import HyFFBackend

    class CompiledEngineProcessLimitError(RuntimeError):
        pass

    class _MockModel:
        def create_engine(self, *args, **kwargs):
            raise CompiledEngineProcessLimitError("compiled engine construction refused: per-process limit reached")

    backend = HyFFBackend.__new__(HyFFBackend)
    backend.model_name = "moderato"
    backend.engine_mode = "auto"
    backend.device = torch.device("cpu")
    backend._model = _MockModel()
    backend._fast_engines = {}
    backend._fast_engine_disabled = False

    pos = torch.tensor([[0.1, -0.2, 0.3], [-0.4, 0.5, -0.1]], dtype=torch.float32)
    z = torch.tensor([6, 1], dtype=torch.int64)

    with pytest.warns(RuntimeWarning, match="compiled-engine per-process limit"):
        eng = backend._get_fast_engine(pos, z, total_charge=0, multiplicity=1)

    assert eng is None
    assert backend._fast_engine_disabled is True
    # Subsequent calls short-circuit without retrying create_engine
    assert backend._get_fast_engine(pos, z, total_charge=0, multiplicity=1) is None


@pytest.mark.nocuda
def test_rbfe_edge_and_graph_guards_and_unlabelled_ligands(tmp_path):
    import importlib.util
    import pickle
    import types

    from tmd.fe.hyff_reweighting import reweight_rbfe_edge_directory
    from tmd.ff import Forcefield

    mol_a = _embed_smiles("CC")
    mol_a.SetProp("_Name", "lig_a")
    mol_b = _embed_smiles("CCO")
    mol_b.SetProp("_Name", "lig_b")

    # 1. Edge directory guards: constrained dt > 2.5 fs and missing host_config.pkl
    edge_dir = tmp_path / "lig_a_lig_b"
    (edge_dir / "solvent").mkdir(parents=True)
    (edge_dir / "complex").mkdir(parents=True)
    w = Chem.SDWriter(str(edge_dir / "mols.sdf"))
    w.write(mol_a)
    w.write(mol_b)
    w.close()
    with open(edge_dir / "core.pkl", "wb") as fh:
        pickle.dump(np.array([[0, 0], [1, 1]], dtype=np.int32), fh)
    ff = Forcefield.load_from_file("smirnoff_2_0_0_sc.py")
    (edge_dir / "ff.py").write_text(ff.serialize())
    with open(edge_dir / "md_params.pkl", "wb") as fh:
        pickle.dump(types.SimpleNamespace(dt=4.0e-3), fh)

    mock_model = HyFFEnergyModel.from_torch_fn(
        lambda pos, z, q, m: torch.zeros((pos.shape[0],), dtype=pos.dtype, device=pos.device),
        name="zero",
        device="cpu",
    )

    with pytest.raises(ValueError, match="constrained X-H bonds"):
        reweight_rbfe_edge_directory(edge_dir, mock_model, mode="direct")

    # Replace with unconstrained dt, verify missing host_config.pkl raises FileNotFoundError
    with open(edge_dir / "md_params.pkl", "wb") as fh:
        pickle.dump(types.SimpleNamespace(dt=1.5e-3), fh)
    np.savez(edge_dir / "solvent" / "results.npz", pred_dg=1.0, pred_dg_err=0.1)
    np.savez(edge_dir / "complex" / "results.npz", pred_dg=2.0, pred_dg_err=0.2)
    with pytest.raises(FileNotFoundError, match="host_config.pkl"):
        reweight_rbfe_edge_directory(edge_dir, mock_model, mode="direct")

    # 2. Graph CLI: unlabelled (prospective) ligands + partial legs + NEQ cache scoping
    script_path = __import__("pathlib").Path(__file__).resolve().parents[1] / "examples" / "reweight_rbfe_graph_hyff.py"
    spec = importlib.util.spec_from_file_location("reweight_rbfe_graph_hyff", script_path)
    assert spec is not None and spec.loader is not None
    graph_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(graph_mod)

    mols_by_name = {"lig_a": mol_a, "lig_b": mol_b}
    edges_data = [
        {"mol_a": "lig_a", "mol_b": "lig_b"},
        {"mol_a": "lig_a", "mol_b": "lig_missing"},
    ]
    node_corrs = {
        "lig_a": {
            "solvent": {"dG_kj": 1.0, "dG_err_kj": 0.1, "energy_offset_kj": -100.0},
            "complex": {"dG_kj": 2.0, "dG_err_kj": 0.1, "energy_offset_kj": -100.0},
        },
        "lig_b": {
            "solvent": {"dG_kj": 3.0, "dG_err_kj": 0.1, "energy_offset_kj": -200.0},
            "complex": {"dG_kj": 6.0, "dG_err_kj": 0.1, "energy_offset_kj": -200.0},
        },
    }
    with pytest.warns(UserWarning, match="Skipping edge lig_a->lig_missing"):
        edge_records = graph_mod.assemble_edge_records(
            tmp_path, edges_data, node_corrs, mols_by_name, "kcal/mol experimental dG", "kcal/mol"
        )
    assert len(edge_records) == 1
    assert edge_records[0]["exp_ddg_kcal"] is None
    metrics_empty = graph_mod.compute_regression_metrics(np.array([]), np.array([]))
    assert metrics_empty["n"] == 0 and np.isnan(metrics_empty["rmse_kcal"])

    # Cache path must change when NEQ hyperparameters change
    args_a = types.SimpleNamespace(
        mode="neq",
        model="mol-flash",
        stage2_model=None,
        temperature=300.0,
        n_switches=30,
        n_steps=1000,
        dt_fs=1.0,
        schedule="linear",
        bidirectional=False,
        seed=2025,
    )
    args_b = types.SimpleNamespace(**{**vars(args_a), "n_steps": 2000})
    path_a, _ = graph_mod._cache_path_for_run(tmp_path, args_a)
    path_b, _ = graph_mod._cache_path_for_run(tmp_path, args_b)
    assert path_a != path_b


def test_gpu_neq_nonconstant_stiffness_perturbation_exact_free_energy():
    """GPU Tier 1B physics check with NON-CONSTANT ML forces through DLPackPotential_f32 + Context_f32.

    Perturbs a diatomic molecule (OH-) from its classical MM bond (k0, r0) to a
    softer ML harmonic bond (k1 = 0.25 * k0, r1 = r0 + 0.015 nm) + constant shift C.
    Compares GPU Crooks BAR free energy against the exact 1D radial integral.
    """
    from scipy.integrate import quad

    from tmd.fe.hyff import (
        ANGSTROM_TO_NM,
        EV_PER_ANGSTROM_TO_KJ_MOL_PER_NM,
        build_ligand_intramolecular_mm_potentials,
    )
    from tmd.fe.hyff_reweighting import _has_cuda_custom_ops, run_neq_endstate_correction
    from tmd.ff import Forcefield
    from tmd.potentials import HarmonicBond

    if not _has_cuda_custom_ops() or not torch.cuda.is_available():
        pytest.skip("Requires Linux CUDA build of custom_ops and a CUDA-enabled PyTorch GPU")

    mol = Chem.AddHs(Chem.MolFromSmiles("[OH-]"))
    rdDistGeom.EmbedMolecule(mol, randomSeed=42)
    ff = Forcefield.load_from_file("smirnoff_2_0_0_sc.py")

    lig_mm_bps = build_ligand_intramolecular_mm_potentials(mol, ff)
    bond_bp = next(bp for bp in lig_mm_bps if isinstance(bp.potential, HarmonicBond))
    k0 = float(bond_bp.params[0, 0])
    r0 = float(bond_bp.params[0, 1])

    # Non-constant ML potential: 0.25x softer bond + shifted equilibrium length + constant energy shift
    k1 = 0.25 * k0
    r1 = r0 + 0.015
    c_shift_kj = 5.0

    temperature = DEFAULT_TEMP
    kT = BOLTZ * temperature
    beta = 1.0 / kT

    # Exact radial partition functions Z(k, r_eq) = int_0^inf r^2 exp(-0.5 * beta * k * (r - r_eq)^2) dr
    def _radial_z(k_val: float, r_eq: float) -> float:
        sigma = np.sqrt(kT / k_val)
        lo = max(1e-6, r_eq - 10.0 * sigma)
        hi = r_eq + 10.0 * sigma
        val, _ = quad(lambda r: (r**2) * np.exp(-0.5 * beta * k_val * (r - r_eq) ** 2), lo, hi)
        return float(val)

    dG_exact_kj = c_shift_kj - kT * np.log(_radial_z(k1, r1) / _radial_z(k0, r0))

    # Sample exact equilibrium coordinates for State 0 and State 1 by rejection sampling r^2 * Gaussian
    rng = np.random.default_rng(2026)

    def _sample_diatomic(k_val: float, r_eq: float, n: int) -> np.ndarray:
        sigma = np.sqrt(kT / k_val)
        r_max = r_eq + 6.0 * sigma
        radii = []
        while len(radii) < n:
            r_prop = rng.normal(r_eq, sigma, size=4 * n)
            r_prop = r_prop[(r_prop > 1e-4) & (r_prop < r_max)]
            u_acc = rng.uniform(0.0, r_max**2, size=len(r_prop))
            radii.extend(r_prop[u_acc < r_prop**2].tolist())
        r_arr = np.asarray(radii[:n], dtype=np.float64)
        dirs = rng.normal(size=(n, 3))
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        coords = np.zeros((n, 2, 3), dtype=np.float64)
        coords[:, 0, :] = -0.5 * r_arr[:, None] * dirs
        coords[:, 1, :] = +0.5 * r_arr[:, None] * dirs
        return coords

    n_switches = 64
    fwd_coords = _sample_diatomic(k0, r0, n_switches)
    rev_coords = _sample_diatomic(k1, r1, n_switches)

    class _StiffBondBackend:
        def energy_and_forces_ev(self, pos_ang, z, total_charge, multiplicity, compute_forces=True):
            # pos_ang: (B, 2, 3) on CUDA
            pos_nm = pos_ang.to(torch.float64) * ANGSTROM_TO_NM
            diff = pos_nm[:, 1, :] - pos_nm[:, 0, :]
            dist = torch.linalg.norm(diff, dim=-1)
            u_kj = c_shift_kj + 0.5 * k1 * (dist - r1) ** 2
            e_ev = u_kj / EV_TO_KJ_MOL
            if not compute_forces:
                return e_ev, None
            # dU/dr = k1 * (r - r1); force on atom 1 is -dU/dr * (diff / r)
            unit = diff / dist.unsqueeze(-1).clamp_min(1e-12)
            f1_kj_nm = -(k1 * (dist - r1)).unsqueeze(-1) * unit
            f_kj_nm = torch.stack([-f1_kj_nm, f1_kj_nm], dim=1)
            f_ev_ang = (f_kj_nm / EV_PER_ANGSTROM_TO_KJ_MOL_PER_NM).to(pos_ang.dtype)
            return e_ev, f_ev_ang

    ml_model = HyFFEnergyModel(_StiffBondBackend(), name="stiff_bond_gpu", device="cuda")
    neq_p = NEQSwitchingParams(
        n_switches=n_switches,
        n_steps=200,
        dt=0.5e-3,
        friction=5.0,
        temperature=temperature,
        schedule="linear",
        bidirectional=True,
        use_barostat=False,
        use_gpu=True,
        seed=77,
    )
    res = run_neq_endstate_correction(
        coords_nm=fwd_coords,
        boxes_nm=None,
        mol=mol,
        ff=ff,
        hyff_model=ml_model,
        host_config=None,
        neq_params=neq_p,
        energy_offset_kj=0.0,
        reverse_coords_nm=rev_coords,
    )

    assert res.method == "neq_crooks_bar"
    assert res.is_reliable
    assert abs(res.dG_kj - dG_exact_kj) < max(3.5 * res.dG_err_kj, 0.35), (
        f"GPU NEQ BAR dG={res.dG_kj:.3f} +- {res.dG_err_kj:.3f} kJ/mol vs exact {dG_exact_kj:.3f} kJ/mol"
    )


@pytest.mark.nocuda
def test_torch_potential_unwrap_pbc_in_force_fn():
    mol = _embed_smiles("CCO")
    conf_nm = np.asarray(mol.GetConformer(0).GetPositions(), dtype=np.float64) * 0.1
    box = np.diag([3.0, 3.0, 3.0])

    # Pairwise distance energy depends on intact internal geometry
    def _pair_ev(pos_ang, z, charge, mult):
        diffs = pos_ang[:, :, None, :] - pos_ang[:, None, :, :]
        return 0.01 * torch.sum(diffs**2, dim=(-1, -2, -3))

    model = HyFFEnergyModel.from_torch_fn(_pair_ev, name="pair_pbc", device="cpu")
    pot = model.make_torch_potential(num_atoms=mol.GetNumAtoms(), mol=mol, energy_offset_kj=0.0, unwrap_pbc=True)

    wrapped = conf_nm.copy()
    wrapped[1::2, 0] += 3.0
    wrapped[2::3, 1] -= 3.0

    du_dx_ref, _, u_ref = pot.execute_host(conf_nm, np.array([1.0]), box, True, False, True)
    du_dx_wrap, _, u_wrap = pot.execute_host(wrapped, np.array([1.0]), box, True, False, True)
    assert du_dx_ref is not None and du_dx_wrap is not None and u_ref is not None and u_wrap is not None
    np.testing.assert_allclose(u_wrap, u_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(du_dx_wrap, du_dx_ref, rtol=1e-12, atol=1e-12)


@pytest.mark.nocuda
def test_apply_node_corrections_to_mle_exact_propagation():
    import importlib.util
    from pathlib import Path

    from tmd.constants import KCAL_TO_KJ

    script_path = Path(__file__).resolve().parents[1] / "examples" / "reweight_rbfe_graph_hyff.py"
    spec = importlib.util.spec_from_file_location("reweight_rbfe_graph_hyff", script_path)
    assert spec is not None and spec.loader is not None
    graph_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(graph_mod)

    mle_mm = {
        "lig_a": {"pred_dg": -9.0, "pred_dg_err": 0.10, "exp_dg": -9.5},
        "lig_b": {"pred_dg": -10.5, "pred_dg_err": 0.12, "exp_dg": -10.0},
    }
    node_corrs = {
        "lig_a": {
            "solvent": {"dG_kj": 1.0 * KCAL_TO_KJ, "dG_err_kj": 0.30 * KCAL_TO_KJ, "energy_offset_kj": -500.0},
            "complex": {"dG_kj": 2.0 * KCAL_TO_KJ, "dG_err_kj": 0.40 * KCAL_TO_KJ, "energy_offset_kj": -500.0},
        },
        "lig_b": {
            "solvent": {"dG_kj": 0.0, "dG_err_kj": 0.10 * KCAL_TO_KJ, "energy_offset_kj": -800.0},
            "complex": {"dG_kj": -0.5 * KCAL_TO_KJ, "dG_err_kj": 0.10 * KCAL_TO_KJ, "energy_offset_kj": -800.0},
        },
    }
    # corr_a = +1.0 kcal/mol (err = 0.50), corr_b = -0.5 kcal/mol (err = hypot(0.1, 0.1))
    mle_hyff = graph_mod.apply_node_corrections_to_mle(mle_mm, node_corrs)
    ddg_mm = mle_mm["lig_b"]["pred_dg"] - mle_mm["lig_a"]["pred_dg"]
    ddg_hyff = mle_hyff["lig_b"]["pred_dg"] - mle_hyff["lig_a"]["pred_dg"]
    np.testing.assert_allclose(ddg_hyff, ddg_mm + (-0.5 - 1.0), atol=1e-12)
    np.testing.assert_allclose(mle_hyff["lig_a"]["pred_dg_err"], np.hypot(0.10, 0.50), atol=1e-12)
    np.testing.assert_allclose(mle_hyff["lig_b"]["pred_dg_err"], np.hypot(0.12, np.hypot(0.10, 0.10)), atol=1e-12)
    # Mean alignment to experimental values
    mean_pred = np.mean([mle_hyff["lig_a"]["pred_dg"], mle_hyff["lig_b"]["pred_dg"]])
    mean_exp = np.mean([-9.5, -10.0])
    np.testing.assert_allclose(mean_pred, mean_exp, atol=1e-12)


@pytest.mark.nocuda
def test_pooled_neq_and_adaptive_stage2_neq_fallback():
    from tmd.fe.hyff_reweighting import run_pooled_neq_endstate_correction
    from tmd.ff import Forcefield

    mol = _embed_smiles("C")
    ff = Forcefield.load_from_file("smirnoff_2_0_0_sc.py")
    conf_nm = np.asarray(mol.GetConformer(0).GetPositions(), dtype=np.float64) * 0.1
    rng = np.random.default_rng(123)
    src1 = conf_nm[None, :, :] + rng.normal(scale=0.005, size=(6, mol.GetNumAtoms(), 3))
    src2 = conf_nm[None, :, :] + rng.normal(scale=0.005, size=(6, mol.GetNumAtoms(), 3))

    # Stage 1 and Stage 2 differ strongly enough to trigger Stage-2 ESS collapse (< 30)
    # and exercise adaptive Stage-2 NEQ fallback across 2 pooled sources.
    def _ml1(pos_ang, z, q, m):
        return 0.05 * torch.sum(pos_ang**2, dim=(-1, -2))

    def _ml2(pos_ang, z, q, m):
        return 0.25 * torch.sum((pos_ang - 0.35) ** 2, dim=(-1, -2))

    m1 = HyFFEnergyModel.from_torch_fn(_ml1, name="ml1", device="cpu")
    m2 = HyFFEnergyModel.from_torch_fn(_ml2, name="ml2", device="cpu")
    neq_p = NEQSwitchingParams(
        n_switches=6,
        n_steps=10,
        dt=1.0e-3,
        schedule="cosine",
        use_hmr=True,
        use_gpu=False,
        stage2_adaptive_neq=True,
        stage2_neq_steps=12,
        stage2_ess_threshold=30.0,
    )
    res = run_pooled_neq_endstate_correction(
        sources=[(src1, None, None, None), (src2, None, None, None)],
        mol=mol,
        ff=ff,
        hyff_model=m1,
        neq_params=neq_p,
        energy_offset_kj=0.0,
        stage2_model=m2,
        stage2_energy_offset_kj=0.0,
    )
    assert res.n_samples == 6
    assert np.isfinite(res.dG_kj) and np.isfinite(res.dG_err_kj)
    assert res.method in ("neq_two_stage_exp", "neq_two_stage_neq_exp")


@pytest.mark.nocuda
def test_build_endpoint_mlmm_includes_chiral_atom_not_chiral_bond():
    from tmd.fe.hyff import build_endpoint_mlmm_system
    from tmd.ff import Forcefield
    from tmd.potentials import ChiralAtomRestraint, ChiralBondRestraint

    # Chiral amide/urea molecule has both tetrahedral stereocenter and rotatable amide bond
    mol = _embed_smiles("C[C@H](F)NC(=O)NC")
    ff = Forcefield.load_from_file("smirnoff_2_0_0_sc.py")
    mock_model = HyFFEnergyModel.from_torch_fn(
        lambda pos, z, q, m: torch.zeros((pos.shape[0],), dtype=pos.dtype, device=pos.device),
        name="zero",
        device="cpu",
    )
    mlmm_sys = build_endpoint_mlmm_system(mol, ff, mock_model, host_config=None, energy_offset_kj=0.0)
    pot_types = [type(bp.potential) for bp in mlmm_sys.host_potentials]
    assert ChiralAtomRestraint in pot_types
    assert ChiralBondRestraint not in pot_types
