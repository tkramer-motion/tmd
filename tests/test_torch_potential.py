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

torch = pytest.importorskip("torch")

from tmd.potentials.torch_potential import TorchPotential, make_dlpack_callback


def _harmonic_origin_energy(x_nm, params, box_nm):
    # U(x, k) = 0.5 * k * sum(||x||^2)
    k = (
        params[0]
        if (params is not None and params.numel() > 0)
        else torch.tensor(10.0, dtype=x_nm.dtype, device=x_nm.device)
    )
    return 0.5 * k * torch.sum(x_nm**2, dim=(-1, -2))


@pytest.mark.nocuda
def test_dlpack_callback_energy_forces_and_param_grad():
    rng = np.random.default_rng(42)
    x_np = rng.normal(size=(2, 4, 3)).astype(np.float64)
    p_np = np.array([17.5], dtype=np.float64)
    box_np = np.broadcast_to(np.eye(3, dtype=np.float64) * 5.0, (2, 3, 3)).copy()

    x_t = torch.as_tensor(x_np)
    p_t = torch.as_tensor(p_np)
    box_t = torch.as_tensor(box_np)
    out_du_dx = torch.zeros_like(x_t)
    out_du_dp = torch.zeros_like(p_t)
    out_u = torch.zeros((2,), dtype=torch.float64)

    cb = make_dlpack_callback(_harmonic_origin_energy)
    cb(
        torch.utils.dlpack.to_dlpack(x_t),
        torch.utils.dlpack.to_dlpack(p_t),
        torch.utils.dlpack.to_dlpack(box_t),
        torch.utils.dlpack.to_dlpack(out_du_dx),
        torch.utils.dlpack.to_dlpack(out_du_dp),
        torch.utils.dlpack.to_dlpack(out_u),
        0,
    )

    expected_u = 0.5 * p_np[0] * np.sum(x_np**2, axis=(1, 2))
    expected_du_dx = p_np[0] * x_np
    expected_du_dp = np.array([0.5 * np.sum(x_np**2)])

    np.testing.assert_allclose(out_u.numpy(), expected_u, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out_du_dx.numpy(), expected_du_dx, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out_du_dp.numpy(), expected_du_dp, rtol=1e-12, atol=1e-12)

    # Energy-only call (du_dx=None, du_dp=None) must skip autograd and still produce exact energy
    out_u_only = torch.zeros((2,), dtype=torch.float64)
    cb(
        torch.utils.dlpack.to_dlpack(x_t),
        torch.utils.dlpack.to_dlpack(p_t),
        torch.utils.dlpack.to_dlpack(box_t),
        None,
        None,
        torch.utils.dlpack.to_dlpack(out_u_only),
        0,
    )
    np.testing.assert_allclose(out_u_only.numpy(), expected_u, rtol=1e-12, atol=1e-12)


@pytest.mark.nocuda
def test_torch_potential_subset_atoms_and_force_fn():
    rng = np.random.default_rng(7)
    n_atoms = 10
    atom_idxs = np.array([2, 5, 8], dtype=np.int32)
    coords = rng.normal(size=(n_atoms, 3))
    box = np.eye(3) * 4.0
    params = np.array([12.0])

    force_fn_calls = [0]

    def _force_fn(x_nm, p, b):
        force_fn_calls[0] += 1
        k = p[0]
        u = 0.5 * k * torch.sum(x_nm**2, dim=(-1, -2))
        du_dx = k * x_nm
        return u, du_dx

    pot = TorchPotential(
        num_atoms=n_atoms,
        energy_fn=_harmonic_origin_energy,
        atom_idxs=atom_idxs,
        force_fn=_force_fn,
    )

    du_dx, du_dp, u = pot.execute_host(coords, params, box, compute_du_dx=True, compute_du_dp=False, compute_u=True)
    assert force_fn_calls[0] == 1
    assert du_dp is None
    assert du_dx is not None
    assert du_dx.shape == (n_atoms, 3)

    # Non-subset atoms must have strictly zero gradient
    mask = np.ones(n_atoms, dtype=bool)
    mask[atom_idxs] = False
    np.testing.assert_array_equal(du_dx[mask], 0.0)
    np.testing.assert_allclose(du_dx[atom_idxs], params[0] * coords[atom_idxs], rtol=1e-12)
    np.testing.assert_allclose(u, 0.5 * params[0] * np.sum(coords[atom_idxs] ** 2), rtol=1e-12)

    # Requesting du_dp falls back to autograd through energy_fn
    du_dx2, du_dp2, u2 = pot.execute_host(coords, params, box, compute_du_dx=True, compute_du_dp=True, compute_u=True)
    assert force_fn_calls[0] == 1  # did not use force_fn when du_dp was requested
    np.testing.assert_allclose(du_dx2, du_dx, rtol=1e-12)
    np.testing.assert_allclose(du_dp2, np.array([0.5 * np.sum(coords[atom_idxs] ** 2)]), rtol=1e-12)
    np.testing.assert_allclose(u2, u, rtol=1e-12)


@pytest.mark.nocuda
def test_torch_potential_validation_and_combine():
    with pytest.raises(ValueError, match="out of bounds"):
        TorchPotential(num_atoms=5, energy_fn=_harmonic_origin_energy, atom_idxs=np.array([0, 5], dtype=np.int32))
    with pytest.raises(ValueError, match="duplicates"):
        TorchPotential(num_atoms=5, energy_fn=_harmonic_origin_energy, atom_idxs=np.array([1, 1], dtype=np.int32))

    idxs = np.array([1, 3], dtype=np.int32)
    p1 = TorchPotential(num_atoms=5, energy_fn=_harmonic_origin_energy, atom_idxs=idxs, num_systems=1)
    p2 = TorchPotential(num_atoms=5, energy_fn=_harmonic_origin_energy, atom_idxs=idxs, num_systems=2)
    combined = p1.combine(p2)
    assert combined.num_systems == 3
    np.testing.assert_array_equal(combined.subset_idxs, idxs)


def test_dlpack_potential_gpu_matches_host_and_runs_in_context():
    """End-to-end GPU test of C++/CUDA DLPackPotential_f32/f64 and Context_f32."""
    from tmd.fe.hyff_reweighting import _has_cuda_custom_ops

    if not _has_cuda_custom_ops() or not torch.cuda.is_available():
        pytest.skip("Requires Linux CUDA build of custom_ops and a CUDA-enabled PyTorch GPU")

    from tmd.lib import LangevinIntegrator, custom_ops
    from tmd.potentials import HarmonicBond, make_summed_potential

    rng = np.random.default_rng(123)
    n_atoms = 8
    atom_idxs = np.array([1, 3, 6], dtype=np.int32)
    coords = rng.normal(scale=0.3, size=(n_atoms, 3))
    box = np.eye(3) * 4.0
    params = np.array([25.0])

    pot = TorchPotential(num_atoms=n_atoms, energy_fn=_harmonic_origin_energy, atom_idxs=atom_idxs)
    ref_du_dx, ref_du_dp, ref_u = pot.execute_host(
        coords, params, box, compute_du_dx=True, compute_du_dp=True, compute_u=True
    )

    for prec, tol in ((np.float64, 1e-6), (np.float32, 1e-4)):
        gpu_pot = pot.to_gpu(prec).unbound_impl
        du_dx, du_dp, u = gpu_pot.execute(
            coords.astype(prec),
            params.astype(prec),
            box.astype(prec),
            compute_du_dx=True,
            compute_du_dp=True,
            compute_u=True,
        )
        np.testing.assert_allclose(u, ref_u, rtol=tol, atol=tol)
        np.testing.assert_allclose(du_dx, ref_du_dx, rtol=tol, atol=tol)
        np.testing.assert_allclose(du_dp, ref_du_dp, rtol=tol, atol=tol)

    # Compose DLPackPotential alongside HarmonicBond in SummedPotential and Context_f32
    hb = HarmonicBond(n_atoms, np.array([[0, 1], [1, 3]], dtype=np.int32)).bind(
        np.array([[1000.0, 0.15], [1000.0, 0.15]], dtype=np.float32)
    )
    ml_bp = pot.bind(np.array([10.0], dtype=np.float32))
    summed = make_summed_potential([hb, ml_bp]).to_gpu(np.float32).bound_impl
    du_dx_sum, u_sum = summed.execute(coords.astype(np.float32), box.astype(np.float32), True, True)
    assert np.all(np.isfinite(du_dx_sum)) and np.isfinite(u_sum)

    intg = LangevinIntegrator(300.0, 1e-3, 1.0, np.full(n_atoms, 12.0, dtype=np.float32), 2025).impl()
    ctxt = custom_ops.Context_f32(
        coords.astype(np.float32),
        np.zeros((n_atoms, 3), dtype=np.float32),
        box.astype(np.float32),
        intg,
        [hb.to_gpu(np.float32).bound_impl, ml_bp.to_gpu(np.float32).bound_impl],
    )
    ctxt.initialize()
    for lam in np.linspace(0.0, 1.0, 10):
        ctxt.get_potentials()[1].set_params(np.array([10.0 * lam], dtype=np.float32))
        ctxt.step()
    ctxt.finalize()
    x_final = ctxt.get_x_t()
    assert np.all(np.isfinite(x_final))


def test_dlpack_potential_gpu_batched_and_memory_stability():
    """Verify batched DLPackPotential (num_systems > 1) and no PyTorch CUDA memory leaks."""
    from tmd.fe.hyff_reweighting import _has_cuda_custom_ops

    if not _has_cuda_custom_ops() or not torch.cuda.is_available():
        pytest.skip("Requires Linux CUDA build of custom_ops and a CUDA-enabled PyTorch GPU")

    rng = np.random.default_rng(77)
    n_sys, n_atoms = 4, 12
    atom_idxs = np.array([2, 5, 7, 10], dtype=np.int32)
    pot = TorchPotential(
        num_atoms=n_atoms,
        energy_fn=_harmonic_origin_energy,
        atom_idxs=atom_idxs,
        num_systems=n_sys,
    )

    x_b = rng.normal(scale=0.2, size=(n_sys, n_atoms, 3)).astype(np.float32)
    box_b = np.broadcast_to(np.eye(3, dtype=np.float32) * 4.0, (n_sys, 3, 3)).copy()
    p_b = np.array([15.0], dtype=np.float32)

    gpu_bp = pot.to_gpu(np.float32).bind(p_b).bound_impl
    du_dx_g, u_g = gpu_bp.execute(x_b, box_b, True, True)
    du_dx_h, _, u_h = pot.execute_host(x_b, p_b, box_b, True, False, True)
    np.testing.assert_allclose(u_g, u_h, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(du_dx_g, du_dx_h, rtol=1e-4, atol=1e-4)

    # Repeated execution must not accumulate PyTorch CUDA allocations
    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated()
    for _ in range(100):
        gpu_bp.execute(x_b, box_b, True, True)
    torch.cuda.synchronize()
    mem_after = torch.cuda.memory_allocated()
    assert mem_after == mem_before


@pytest.mark.nocuda
def test_hyff_torch_potential_batched_per_replica_params():
    """Verify HyFFEnergyModel.make_torch_potential supports distinct per-replica lambda params."""
    from rdkit import Chem
    from rdkit.Chem import rdDistGeom

    from tmd.fe.hyff import HyFFEnergyModel

    mol = Chem.AddHs(Chem.MolFromSmiles("C"))
    rdDistGeom.EmbedMolecule(mol, randomSeed=42)

    def _mock_ev(pos_ang, z, charge, mult):
        return 0.5 * torch.sum(pos_ang**2, dim=(-1, -2))

    model = HyFFEnergyModel.from_torch_fn(_mock_ev, name="mock_batched", device="cpu")
    lig_idxs = np.arange(3, 8, dtype=np.int32)
    p1 = model.make_torch_potential(num_atoms=8, mol=mol, atom_idxs=lig_idxs, energy_offset_kj=0.0, num_systems=1)
    combined = p1.combine(p1)
    assert combined.num_systems == 2

    rng = np.random.default_rng(19)
    coords = rng.normal(scale=0.2, size=(2, 8, 3))
    boxes = np.broadcast_to(np.eye(3) * 5.0, (2, 3, 3)).copy()
    per_replica_lam = np.array([0.2, 0.8], dtype=np.float64)

    # Evaluate unit-scaled energies/forces for each replica independently
    du_dx_0, _, u_0 = p1.execute_host(coords[0], np.array([1.0]), boxes[0], True, False, True)
    du_dx_1, _, u_1 = p1.execute_host(coords[1], np.array([1.0]), boxes[1], True, False, True)
    assert du_dx_0 is not None and du_dx_1 is not None and u_0 is not None and u_1 is not None

    # Force-fn path (compute_du_dp=False) with per-replica lambda=[0.2, 0.8]
    du_dx_b, _, u_b = combined.execute_host(coords, per_replica_lam, boxes, True, False, True)
    assert du_dx_b is not None and u_b is not None
    np.testing.assert_allclose(u_b, [0.2 * u_0, 0.8 * u_1], rtol=1e-11)
    np.testing.assert_allclose(du_dx_b[0], 0.2 * du_dx_0, rtol=1e-11)
    np.testing.assert_allclose(du_dx_b[1], 0.8 * du_dx_1, rtol=1e-11)

    # Autograd energy_fn path (compute_du_dp=True) must agree identically
    du_dx_ag, du_dp_ag, u_ag = combined.execute_host(coords, per_replica_lam, boxes, True, True, True)
    assert du_dx_ag is not None and du_dp_ag is not None and u_ag is not None
    np.testing.assert_allclose(u_ag, u_b, rtol=1e-11)
    np.testing.assert_allclose(du_dx_ag, du_dx_b, rtol=1e-11)
    np.testing.assert_allclose(du_dp_ag, [u_0, u_1], rtol=1e-11)


def test_dlpack_potential_gpu_npt_barostat_overwrites_energy():
    """Regression test: DLPackPotential must overwrite d_u (not +=) during NPT barostat moves.

    A constant energy shift (+50,000 kJ/mol, zero force) must leave single-system
    MonteCarloBarostat volume-move acceptance identical to running without it.
    """
    from tmd.fe.hyff_reweighting import _has_cuda_custom_ops

    if not _has_cuda_custom_ops() or not torch.cuda.is_available():
        pytest.skip("Requires Linux CUDA build of custom_ops and a CUDA-enabled PyTorch GPU")

    from tmd.constants import DEFAULT_PRESSURE, DEFAULT_TEMP
    from tmd.ff import Forcefield
    from tmd.lib import LangevinIntegrator, custom_ops
    from tmd.md import builders
    from tmd.md.barostat.utils import get_bond_list, get_group_indices
    from tmd.potentials import HarmonicBond

    ff = Forcefield.load_from_file("smirnoff_2_0_0_sc.py")
    host_config = builders.build_water_system(2.5, ff.water_ff)
    x0 = host_config.conf.astype(np.float32)
    v0 = np.zeros_like(x0)
    box0 = host_config.box.astype(np.float32)
    masses = np.asarray(host_config.masses, dtype=np.float32)

    bond_bp = next(bp for bp in host_config.host_system.get_U_fns() if isinstance(bp.potential, HarmonicBond))
    group_idxs = get_group_indices(get_bond_list(bond_bp.potential), len(masses))

    def _const_energy(x_nm, params, box_nm):
        return torch.full((x_nm.shape[0],), 50_000.0, dtype=x_nm.dtype, device=x_nm.device)

    def _const_force(x_nm, params, box_nm):
        return _const_energy(x_nm, params, box_nm), torch.zeros_like(x_nm)

    const_ml = TorchPotential(
        num_atoms=len(masses),
        energy_fn=_const_energy,
        atom_idxs=np.array([0, 1, 2], dtype=np.int32),
        force_fn=_const_force,
    ).bind(np.array([1.0], dtype=np.float32))

    def _run_npt(include_const_ml: bool) -> np.ndarray:
        bps = [bp.to_gpu(np.float32).bound_impl for bp in host_config.host_system.get_U_fns()]
        if include_const_ml:
            bps.append(const_ml.to_gpu(np.float32).bound_impl)
        intg = LangevinIntegrator(DEFAULT_TEMP, 1.5e-3, 1.0, masses, 2025).impl()
        baro = custom_ops.MonteCarloBarostat_f32(
            len(masses),
            DEFAULT_PRESSURE,
            DEFAULT_TEMP,
            group_idxs,
            5,
            bps,
            2026,
            True,
            0.0,
        )
        ctxt = custom_ops.Context_f32(x0, v0, box0, intg, bps, movers=[baro])
        ctxt.initialize()
        for _ in range(50):
            ctxt.step()
        ctxt.finalize()
        return ctxt.get_box().copy()

    box_ref = _run_npt(include_const_ml=False)
    box_with_ml = _run_npt(include_const_ml=True)

    # Confirm at least one barostat volume move was accepted and both boxes match identically
    assert not np.allclose(box_ref, box0, atol=1e-6)
    np.testing.assert_allclose(box_with_ml, box_ref, rtol=1e-5, atol=1e-5)
