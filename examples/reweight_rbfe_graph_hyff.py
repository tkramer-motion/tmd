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

"""Per-node pooled HyFF End-State Reweighting for an entire RBFE graph directory.

Exploits the thermodynamic node-property of end-state corrections:
  * An RBFE graph with N ligands and E edges requires only ``2 * N`` unique
    ``(leg, ligand)`` endpoint corrections instead of ``4 * E`` (2.5-4x faster).
  * Because ``ddG_corr(A -> B) = corr(B) - corr(A)`` is an exact difference of
    node potentials, adding it to the RBFE graph introduces ZERO cycle-closure
    hysteresis!
  * Saves per-node checkpoints (``hyff_node_corrections.json``) so long runs
    are safely resumable, and outputs side-by-side classical vs HyFF edge &
    MLE node accuracy metrics (RMSE, MAE, R^2, Pearson r, Spearman rho, Kendall tau).
"""

import csv
import hashlib
import json
import os
import pickle
import time
import warnings
from argparse import ArgumentParser
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import networkx as nx
import numpy as np
from rdkit import Chem
from scipy.stats import kendalltau, pearsonr, spearmanr

from tmd.constants import DEFAULT_TEMP, KCAL_TO_KJ
from tmd.fe.hyff import HyFFEnergyModel, get_endstate_real_atom_idxs
from tmd.fe.hyff_reweighting import (
    NEQSwitchingParams,
    reweight_endstate_frames,
    run_pooled_neq_endstate_correction,
)
from tmd.fe.mle import infer_node_vals_and_errs_networkx
from tmd.fe.utils import get_mol_experimental_value, read_sdf_mols_by_name
from tmd.ff import Forcefield


def _try_get_exp_dg_kcal(mol: Chem.Mol, experimental_field: str, experimental_units: str) -> Optional[float]:
    """Return experimental dG in kcal/mol, or None if the ligand is unlabelled."""
    try:
        return float(get_mol_experimental_value(mol, experimental_field, experimental_units) / KCAL_TO_KJ)
    except KeyError:
        return None


def _check_unconstrained_md_params(md_params_path: Path) -> None:
    """Reject edges/graphs simulated with constrained X-H bonds (dt > 2.5 fs)."""
    if not md_params_path.is_file():
        return
    with open(md_params_path, "rb") as fh:
        md_params = pickle.load(fh)
    if getattr(md_params, "dt", 0.0) > 2.5e-3:
        raise ValueError(
            f"Simulation metadata at {md_params_path} uses constrained X-H bonds "
            f"(dt={md_params.dt * 1e3:.2f} fs > 2.5 fs), which is incompatible with "
            "unconstrained HyFF end-state reweighting/NEQ."
        )


def _build_cache_metadata(args: Any) -> dict[str, Any]:
    """Return the configuration metadata that defines a valid node-correction cache."""
    meta: dict[str, Any] = {
        "mode": args.mode,
        "model": args.model,
        "stage2_model": args.stage2_model if args.mode == "two_stage" else None,
        "long_range": getattr(args, "long_range", None),
        "temperature": float(args.temperature),
    }
    if args.mode != "direct":
        meta.update(
            {
                "n_switches": int(args.n_switches),
                "solvent_switch_multiplier": float(getattr(args, "solvent_switch_multiplier", 1.0)),
                "n_steps": int(args.n_steps),
                "dt_fs": float(args.dt_fs),
                "schedule": str(args.schedule),
                "bidirectional": bool(args.bidirectional),
                "use_hmr": bool(not getattr(args, "no_hmr", False)),
                "use_barostat": bool(not getattr(args, "no_barostat", False)),
                "stage2_adaptive_neq": bool(not getattr(args, "no_stage2_adaptive_neq", False)),
                "stage2_neq_steps": int(getattr(args, "stage2_neq_steps", 150)),
                "seed": int(args.seed),
                "pooled_edges": True,
            }
        )
    return meta


def _cache_path_for_run(graph_dir: Path, args: Any) -> tuple[Path, dict[str, Any]]:
    """Build a parameter-scoped cache filename so changing NEQ settings never reuses stale results."""
    meta = _build_cache_metadata(args)
    base_tag = f"{args.mode}_{args.model}_{args.stage2_model or 'none'}"
    if args.mode == "direct":
        return graph_dir / f"hyff_node_corrections_{base_tag}.json", meta
    digest = hashlib.sha256(json.dumps(meta, sort_keys=True).encode("utf-8")).hexdigest()[:10]
    return graph_dir / f"hyff_node_corrections_{base_tag}_{digest}.json", meta


def compute_regression_metrics(pred: np.ndarray, exp: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, R^2, Pearson r, Spearman rho, Kendall tau."""
    pred = np.asarray(pred, dtype=np.float64)
    exp = np.asarray(exp, dtype=np.float64)
    if pred.size == 0 or exp.size == 0:
        return {
            "n": 0,
            "rmse_kcal": float("nan"),
            "mae_kcal": float("nan"),
            "r2": float("nan"),
            "pearson_r": float("nan"),
            "spearman_rho": float("nan"),
            "kendall_tau": float("nan"),
        }
    diff = pred - exp
    rmse = float(np.sqrt(np.mean(diff**2)))
    mae = float(np.mean(np.abs(diff)))
    r_val = float(pearsonr(pred, exp).statistic) if len(pred) >= 2 else float("nan")
    rho_val = float(spearmanr(pred, exp).statistic) if len(pred) >= 2 else float("nan")
    tau_val = float(kendalltau(pred, exp).statistic) if len(pred) >= 2 else float("nan")
    return {
        "n": int(len(pred)),
        "rmse_kcal": rmse,
        "mae_kcal": mae,
        "r2": r_val**2 if np.isfinite(r_val) else float("nan"),
        "pearson_r": r_val,
        "spearman_rho": rho_val,
        "kendall_tau": tau_val,
    }


def _collect_node_sources(
    graph_dir: Path,
    edges_data: list[dict[str, Any]],
) -> dict[str, dict[str, list[tuple[Path, float, str, str]]]]:
    """Map each ``ligand_name`` -> ``leg`` -> list of ``(edge_dir, lamb, mol_a_name, mol_b_name)``."""
    node_sources: dict[str, dict[str, list[tuple[Path, float, str, str]]]] = {}
    for edge in edges_data:
        name_a, name_b = edge["mol_a"], edge["mol_b"]
        edge_dir = graph_dir / f"{name_a}_{name_b}"
        if not edge_dir.is_dir():
            continue
        for leg in ("solvent", "complex"):
            leg_dir = edge_dir / leg
            if not (leg_dir / "lambda0_traj.npz").is_file() or not (leg_dir / "lambda1_traj.npz").is_file():
                continue
            node_sources.setdefault(name_a, {"solvent": [], "complex": []})[leg].append((edge_dir, 0.0, name_a, name_b))
            node_sources.setdefault(name_b, {"solvent": [], "complex": []})[leg].append((edge_dir, 1.0, name_a, name_b))
    return node_sources


def _run_mle_on_edges(
    edge_records: list[dict[str, Any]],
    mols_by_name: dict[str, Chem.Mol],
    ddg_key: str,
    err_key: str,
    experimental_field: str,
    experimental_units: str,
) -> dict[str, dict[str, Optional[float]]]:
    if not edge_records:
        return {}
    g = nx.DiGraph()
    for name, mol in mols_by_name.items():
        exp_dg = _try_get_exp_dg_kcal(mol, experimental_field, experimental_units)
        if exp_dg is not None:
            g.add_node(name, node_exp=exp_dg)
    for rec in edge_records:
        g.add_edge(
            rec["mol_a"],
            rec["mol_b"],
            edge_pred=rec[ddg_key],
            edge_pred_std=rec[err_key],
        )
    res = infer_node_vals_and_errs_networkx(
        g,
        edge_diff_prop="edge_pred",
        edge_stddev_prop="edge_pred_std",
        ref_node_val_prop="node_exp",
        ref_node_stddev_prop="node_exp_std",
    )
    out: dict[str, dict[str, Optional[float]]] = {}
    for n, data in res.nodes(data=True):
        if "inferred_dg" in data:
            out[n] = {
                "pred_dg": float(data["inferred_dg"]),
                "pred_dg_err": float(data["inferred_dg_stddev"]),
                "exp_dg": float(data["node_exp"]) if "node_exp" in data else None,
            }
    return out


def assemble_edge_records(
    graph_dir: Path,
    edges_data: list[dict[str, Any]],
    node_corrs: dict[str, dict[str, Any]],
    mols_by_name: dict[str, Chem.Mol],
    experimental_field: str,
    experimental_units: str,
) -> list[dict[str, Any]]:
    """Combine classical MM edge results with per-node HyFF corrections.

    Skips edges missing either leg or missing per-node corrections (with a
    warning), and sets ``exp_ddg_kcal`` to ``None`` for unlabelled ligands.
    """
    edge_records: list[dict[str, Any]] = []
    for edge in edges_data:
        name_a, name_b = edge["mol_a"], edge["mol_b"]
        edge_dir = graph_dir / f"{name_a}_{name_b}"
        solv_res_path = edge_dir / "solvent" / "results.npz"
        comp_res_path = edge_dir / "complex" / "results.npz"
        if not solv_res_path.is_file() or not comp_res_path.is_file():
            warnings.warn(f"Skipping edge {name_a}->{name_b}: missing solvent/complex results.npz", stacklevel=2)
            continue
        if (
            "complex" not in node_corrs.get(name_a, {})
            or "solvent" not in node_corrs.get(name_a, {})
            or "complex" not in node_corrs.get(name_b, {})
            or "solvent" not in node_corrs.get(name_b, {})
        ):
            warnings.warn(
                f"Skipping edge {name_a}->{name_b}: missing solvent or complex HyFF node correction",
                stacklevel=2,
            )
            continue

        solv_res = dict(np.load(solv_res_path))
        comp_res = dict(np.load(comp_res_path))
        ddg_mm_kj = float(comp_res["pred_dg"]) - float(solv_res["pred_dg"])
        ddg_mm_err_kj = float(np.hypot(float(comp_res["pred_dg_err"]), float(solv_res["pred_dg_err"])))

        # Per-ligand net correction (restoring offsets explicitly for exact cancellation)
        ca = node_corrs[name_a]["complex"]
        sa = node_corrs[name_a]["solvent"]
        cb = node_corrs[name_b]["complex"]
        sb = node_corrs[name_b]["solvent"]

        corr_a_kj = (ca["dG_kj"] + ca["energy_offset_kj"]) - (sa["dG_kj"] + sa["energy_offset_kj"])
        corr_b_kj = (cb["dG_kj"] + cb["energy_offset_kj"]) - (sb["dG_kj"] + sb["energy_offset_kj"])
        ddg_corr_kj = corr_b_kj - corr_a_kj
        ddg_corr_err_kj = float(np.linalg.norm([ca["dG_err_kj"], sa["dG_err_kj"], cb["dG_err_kj"], sb["dG_err_kj"]]))

        ddg_hyff_kj = ddg_mm_kj + ddg_corr_kj
        ddg_hyff_err_kj = float(np.hypot(ddg_mm_err_kj, ddg_corr_err_kj))

        exp_a = _try_get_exp_dg_kcal(mols_by_name[name_a], experimental_field, experimental_units)
        exp_b = _try_get_exp_dg_kcal(mols_by_name[name_b], experimental_field, experimental_units)
        exp_ddg: Optional[float] = (exp_b - exp_a) if (exp_a is not None and exp_b is not None) else None

        edge_records.append(
            {
                "mol_a": name_a,
                "mol_b": name_b,
                "exp_ddg_kcal": exp_ddg,
                "mm_ddg_kcal": ddg_mm_kj / KCAL_TO_KJ,
                "mm_ddg_err_kcal": ddg_mm_err_kj / KCAL_TO_KJ,
                "hyff_corr_kcal": ddg_corr_kj / KCAL_TO_KJ,
                "hyff_corr_err_kcal": ddg_corr_err_kj / KCAL_TO_KJ,
                "hyff_ddg_kcal": ddg_hyff_kj / KCAL_TO_KJ,
                "hyff_ddg_err_kcal": ddg_hyff_err_kj / KCAL_TO_KJ,
            }
        )
    return edge_records


def apply_node_corrections_to_mle(
    mle_mm: dict[str, dict[str, Optional[float]]],
    node_corrs: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Optional[float]]]:
    """Apply zero-hysteresis per-node HyFF corrections directly to classical MLE node estimates.

    Because ``ddG_corr(A -> B) = corr(B) - corr(A)`` is an exact difference of node
    potentials, solving MLE on the classical MM graph first and adding ``corr(i)``
    at the node level preserves exact classical cycle-closure edge weights and
    avoids artificially underestimating node errors from double-counting correlated
    node corrections across incident edges.
    """
    raw: dict[str, tuple[float, float, Optional[float]]] = {}
    for name, mm_data in mle_mm.items():
        corrs = node_corrs.get(name, {})
        if "complex" not in corrs or "solvent" not in corrs:
            continue
        mm_dg = mm_data["pred_dg"]
        mm_err = mm_data["pred_dg_err"]
        assert mm_dg is not None and mm_err is not None
        c = corrs["complex"]
        s = corrs["solvent"]
        corr_kcal = ((c["dG_kj"] + c["energy_offset_kj"]) - (s["dG_kj"] + s["energy_offset_kj"])) / KCAL_TO_KJ
        corr_err_kcal = float(np.hypot(c["dG_err_kj"], s["dG_err_kj"])) / KCAL_TO_KJ
        raw[name] = (
            float(mm_dg + corr_kcal),
            float(np.hypot(mm_err, corr_err_kcal)),
            mm_data["exp_dg"],
        )

    # Align the single arbitrary additive reference offset over labelled nodes
    diffs = [exp_dg - pred_dg for pred_dg, _, exp_dg in raw.values() if exp_dg is not None]
    offset = float(np.mean(diffs)) if diffs else 0.0

    return {
        name: {
            "pred_dg": pred_dg + offset,
            "pred_dg_err": pred_err,
            "exp_dg": exp_dg,
        }
        for name, (pred_dg, pred_err, exp_dg) in raw.items()
    }


def main() -> None:
    parser = ArgumentParser(description="Per-node pooled HyFF End-State Reweighting for an RBFE graph directory")
    parser.add_argument("--graph_dir", type=Path, required=True, help="Output directory from run_rbfe_graph.py")
    parser.add_argument(
        "--mode",
        choices=["direct", "neq", "two_stage"],
        default="two_stage",
        help="Reweighting mode: direct (Tier 1A), neq (Tier 1B), or two_stage (NEQ -> Stage 2 reweight)",
    )
    parser.add_argument("--model", default="mol-flash", help="Primary HyFF model name (e.g. mol-flash, moderato)")
    parser.add_argument("--stage2_model", default="mol-pro", help="Stage 2 HyFF model name for two_stage mode")
    parser.add_argument(
        "--long_range", default=None, help="Optional HyFF long_range mode (e.g. 'native' or 'auto' for largo)"
    )
    parser.add_argument("--device", default=None, help="PyTorch device")
    parser.add_argument("--n_switches", type=int, default=30, help="NEQ switches per (ligand, leg) endpoint")
    parser.add_argument(
        "--solvent_switch_multiplier",
        type=float,
        default=1.0,
        help="Multiplier for solvent-leg n_switches (e.g. 1.5-2.0 to reduce solvent work variance)",
    )
    parser.add_argument("--n_steps", type=int, default=1000, help="MD steps per NEQ switch")
    parser.add_argument(
        "--dt_fs", type=float, default=1.5, help="NEQ timestep in femtoseconds (safe up to 2 fs w/ HMR)"
    )
    parser.add_argument("--schedule", choices=["linear", "cosine"], default="cosine", help="NEQ lambda schedule")
    parser.add_argument("--bidirectional", action="store_true", help="Bidirectional NEQ + Crooks BAR")
    parser.add_argument("--no_hmr", action="store_true", help="Disable Hydrogen Mass Repartitioning during NEQ")
    parser.add_argument("--no_barostat", action="store_true", help="Disable MonteCarloBarostat during NEQ")
    parser.add_argument("--stage2_neq_steps", type=int, default=150, help="Adaptive Stage-2 NEQ steps on ESS collapse")
    parser.add_argument(
        "--no_stage2_adaptive_neq", action="store_true", help="Disable adaptive Stage-2 NEQ fallback on low ESS"
    )
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMP, help="Temperature in Kelvin")
    parser.add_argument("--seed", type=int, default=2025, help="Random seed")
    parser.add_argument("--experimental_field", default="kcal/mol experimental dG", help="SDF experimental dG property")
    parser.add_argument("--experimental_units", default="kcal/mol", choices=["kcal/mol", "kJ/mol", "uM", "nM"])
    parser.add_argument("--output_tag", default="", help="Optional suffix appended to CSV/JSON output filenames")
    parser.add_argument("--force_overwrite", action="store_true", help="Ignore cached per-node corrections")
    args = parser.parse_args()

    graph_dir = args.graph_dir.expanduser().resolve()
    _check_unconstrained_md_params(graph_dir / "md_params.pkl")
    mols_by_name = read_sdf_mols_by_name(graph_dir / "mols.sdf")
    with open(graph_dir / "edges.json") as fh:
        edges_data = json.load(fh)
    ff = Forcefield.load_from_file(graph_dir / "ff.py")

    node_sources = _collect_node_sources(graph_dir, edges_data)
    if not node_sources:
        raise RuntimeError(f"No completed edges with lambda0/lambda1 trajectories found in {graph_dir}")

    cache_path, cache_meta = _cache_path_for_run(graph_dir, args)
    node_corrs: dict[str, dict[str, Any]] = {}
    if cache_path.is_file() and not args.force_overwrite:
        with open(cache_path) as fh:
            loaded_cache = json.load(fh)
        if loaded_cache.get("_meta") == cache_meta:
            node_corrs = {k: v for k, v in loaded_cache.items() if k != "_meta"}
        else:
            warnings.warn(
                f"Ignoring cache {cache_path} because its configuration metadata does not match the current run.",
                stacklevel=2,
            )

    hyff_model = HyFFEnergyModel.from_hyff(args.model, device=args.device, long_range=args.long_range)
    stage2_model = (
        HyFFEnergyModel.from_hyff(args.stage2_model, device=args.device, long_range=args.long_range)
        if (args.mode == "two_stage" and args.stage2_model)
        else None
    )

    lig_names = sorted(node_sources.keys())
    print(f"Processing {len(lig_names)} unique ligands ({len(lig_names) * 2} endpoints) in mode={args.mode}...")

    t_all = time.perf_counter()
    for idx, lig_name in enumerate(lig_names, 1):
        mol = mols_by_name[lig_name]
        node_corrs.setdefault(lig_name, {})

        ref_offset = hyff_model.compute_reference_offset_kj(mol)
        s2_offset = stage2_model.compute_reference_offset_kj(mol) if stage2_model is not None else None

        for leg in ("solvent", "complex"):
            if leg in node_corrs[lig_name]:
                print(f"  [{idx}/{len(lig_names)}] {lig_name} ({leg}): cached")
                continue

            sources = node_sources[lig_name][leg]
            if not sources:
                warnings.warn(
                    f"Skipping {lig_name} ({leg}): no completed {leg} trajectories found in {graph_dir}",
                    stacklevel=2,
                )
                continue

            # Pool frames/switches across ALL incident HREX edges for this (ligand, leg) node
            t0 = time.perf_counter()
            if args.mode == "direct":
                pooled_lig_coords = []
                pooled_boxes = []
                for edge_dir, lamb, name_a, name_b in sources:
                    _check_unconstrained_md_params(edge_dir / "md_params.pkl")
                    leg_dir = edge_dir / leg
                    with open(edge_dir / "core.pkl", "rb") as fh:
                        core = pickle.load(fh)
                    with open(leg_dir / "host_config.pkl", "rb") as fh:
                        hc = pickle.load(fh)
                    traj_file = "lambda0_traj.npz" if np.isclose(lamb, 0.0) else "lambda1_traj.npz"
                    traj = np.load(leg_dir / traj_file)
                    coords, boxes = traj["coords"], traj["boxes"]
                    n_host = int(len(hc.masses))
                    lig_idxs = np.arange(n_host, coords.shape[1], dtype=np.int32)
                    _, real_idxs = get_endstate_real_atom_idxs(
                        mols_by_name[name_a], mols_by_name[name_b], core, lamb, lig_idxs
                    )
                    pooled_lig_coords.append(coords[:, real_idxs, :])
                    pooled_boxes.append(boxes)

                all_lig_coords = np.concatenate(pooled_lig_coords, axis=0)
                all_boxes = np.concatenate(pooled_boxes, axis=0)
                res = reweight_endstate_frames(
                    coords_nm=all_lig_coords,
                    boxes_nm=all_boxes,
                    mol=mol,
                    ff=ff,
                    hyff_model=hyff_model,
                    real_atom_idxs=None,
                    temperature=args.temperature,
                    energy_offset_kj=ref_offset,
                )
            else:
                leg_n_switches = (
                    max(1, int(round(args.n_switches * args.solvent_switch_multiplier)))
                    if leg == "solvent"
                    else args.n_switches
                )
                leg_neq_params = NEQSwitchingParams(
                    n_switches=leg_n_switches,
                    n_steps=args.n_steps,
                    dt=args.dt_fs * 1e-3,
                    temperature=args.temperature,
                    schedule=args.schedule,
                    seed=args.seed,
                    bidirectional=args.bidirectional,
                    use_hmr=not args.no_hmr,
                    use_barostat=not args.no_barostat,
                    stage2_adaptive_neq=not args.no_stage2_adaptive_neq,
                    stage2_neq_steps=args.stage2_neq_steps,
                )
                pooled_neq_sources = []
                for edge_dir, lamb, name_a, name_b in sources:
                    _check_unconstrained_md_params(edge_dir / "md_params.pkl")
                    leg_dir = edge_dir / leg
                    with open(edge_dir / "core.pkl", "rb") as fh:
                        core = pickle.load(fh)
                    with open(leg_dir / "host_config.pkl", "rb") as fh:
                        hc = pickle.load(fh)
                    traj_file = "lambda0_traj.npz" if np.isclose(lamb, 0.0) else "lambda1_traj.npz"
                    traj = np.load(leg_dir / traj_file)
                    coords, boxes = traj["coords"], traj["boxes"]
                    n_host = int(len(hc.masses))
                    lig_idxs = np.arange(n_host, coords.shape[1], dtype=np.int32)
                    _, real_idxs = get_endstate_real_atom_idxs(
                        mols_by_name[name_a], mols_by_name[name_b], core, lamb, lig_idxs
                    )
                    pooled_neq_sources.append((coords, boxes, hc, real_idxs))

                res = run_pooled_neq_endstate_correction(
                    sources=pooled_neq_sources,
                    mol=mol,
                    ff=ff,
                    hyff_model=hyff_model,
                    neq_params=leg_neq_params,
                    energy_offset_kj=ref_offset,
                    stage2_model=stage2_model,
                    stage2_energy_offset_kj=s2_offset,
                )

            took = time.perf_counter() - t0
            node_corrs[lig_name][leg] = {
                "dG_kj": float(res.dG_kj),
                "dG_err_kj": float(res.dG_err_kj),
                "energy_offset_kj": float(res.energy_offset_kj),
                "ess": float(res.ess),
                "ess_fraction": float(res.ess_fraction),
                "psis_k": float(res.psis_k) if np.isfinite(res.psis_k) else None,
                "n_samples": int(res.n_samples),
                "method": res.method,
                "seconds": float(took),
            }
            with open(cache_path, "w") as fh:
                json.dump({"_meta": cache_meta, **node_corrs}, fh, indent=2)
            print(
                f"  [{idx}/{len(lig_names)}] {lig_name} ({leg}): "
                f"dG={res.dG_kcal:+.3f} +- {res.dG_err_kcal:.3f} kcal/mol, "
                f"ESS={res.ess:.1f}/{res.n_samples} ({took:.1f}s)"
            )

    # Assemble edge-level classical and HyFF-corrected predictions
    edge_records = assemble_edge_records(
        graph_dir=graph_dir,
        edges_data=edges_data,
        node_corrs=node_corrs,
        mols_by_name=mols_by_name,
        experimental_field=args.experimental_field,
        experimental_units=args.experimental_units,
    )
    if not edge_records:
        raise RuntimeError(f"No edges had both solvent and complex results + HyFF corrections in {graph_dir}")

    # Edge-level metrics (computed only over edges with experimental labels)
    labelled_edges = [r for r in edge_records if r["exp_ddg_kcal"] is not None]
    exp_ddg = np.array([r["exp_ddg_kcal"] for r in labelled_edges], dtype=np.float64)
    mm_ddg = np.array([r["mm_ddg_kcal"] for r in labelled_edges], dtype=np.float64)
    hyff_ddg = np.array([r["hyff_ddg_kcal"] for r in labelled_edges], dtype=np.float64)
    edge_mm_metrics = compute_regression_metrics(mm_ddg, exp_ddg)
    edge_hyff_metrics = compute_regression_metrics(hyff_ddg, exp_ddg)

    # Exact node-level MLE: solve MLE on classical MM edges, then add zero-hysteresis node corrections
    mle_mm = _run_mle_on_edges(
        edge_records, mols_by_name, "mm_ddg_kcal", "mm_ddg_err_kcal", args.experimental_field, args.experimental_units
    )
    mle_hyff = apply_node_corrections_to_mle(mle_mm, node_corrs)
    common_nodes = sorted(set(mle_mm.keys()) & set(mle_hyff.keys()))
    labelled_nodes = [n for n in common_nodes if mle_mm[n]["exp_dg"] is not None]
    node_exp = np.array([mle_mm[n]["exp_dg"] for n in labelled_nodes], dtype=np.float64)
    node_mm = np.array([mle_mm[n]["pred_dg"] for n in labelled_nodes], dtype=np.float64)
    node_hyff = np.array([mle_hyff[n]["pred_dg"] for n in labelled_nodes], dtype=np.float64)
    node_mm_metrics = compute_regression_metrics(node_mm, node_exp)
    node_hyff_metrics = compute_regression_metrics(node_hyff, node_exp)

    # Write CSVs and JSON summary
    suffix = f"_{args.output_tag}" if args.output_tag else ""
    tag = f"{args.mode}_{args.model}_{args.stage2_model or 'none'}{suffix}"
    edge_csv = graph_dir / f"ddg_comparison_{tag}.csv"
    with open(edge_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(edge_records[0].keys()))
        w.writeheader()
        w.writerows(edge_records)

    node_csv = graph_dir / f"dg_comparison_{tag}.csv"
    with open(node_csv, "w", newline="") as fh:
        node_writer = csv.writer(fh)
        node_writer.writerow(
            [
                "mol",
                "exp_dg_kcal",
                "mm_mle_dg_kcal",
                "mm_mle_err_kcal",
                "hyff_mle_dg_kcal",
                "hyff_mle_err_kcal",
                "hyff_node_corr_kcal",
                "ess_solvent",
                "ess_complex",
            ]
        )
        for n in common_nodes:
            c = node_corrs[n]["complex"]
            s = node_corrs[n]["solvent"]
            ncorr = ((c["dG_kj"] + c["energy_offset_kj"]) - (s["dG_kj"] + s["energy_offset_kj"])) / KCAL_TO_KJ
            node_writer.writerow(
                [
                    n,
                    "" if mle_mm[n]["exp_dg"] is None else mle_mm[n]["exp_dg"],
                    mle_mm[n]["pred_dg"],
                    mle_mm[n]["pred_dg_err"],
                    mle_hyff[n]["pred_dg"],
                    mle_hyff[n]["pred_dg_err"],
                    ncorr,
                    s["ess"],
                    c["ess"],
                ]
            )

    summary = {
        "mode": args.mode,
        "model": args.model,
        "stage2_model": args.stage2_model,
        "cache_metadata": cache_meta,
        "n_edges_total": len(edge_records),
        "n_nodes_total": len(common_nodes),
        "total_hyff_seconds": time.perf_counter() - t_all,
        "edge_metrics": {"classical_mm": edge_mm_metrics, "hyff_corrected": edge_hyff_metrics},
        "mle_node_metrics": {"classical_mm": node_mm_metrics, "hyff_corrected": node_hyff_metrics},
    }
    summary_json = graph_dir / f"hyff_summary_{tag}.json"
    with open(summary_json, "w") as fh:
        json.dump(summary, fh, indent=2)

    print("\n" + "=" * 72)
    print(f"RBFE Graph Accuracy Comparison ({tag}) | total HyFF time: {summary['total_hyff_seconds']:.1f}s")
    print("=" * 72)
    if edge_mm_metrics["n"] == 0 and node_mm_metrics["n"] == 0:
        print(
            f"\nProspective graph ({len(edge_records)} edges, {len(common_nodes)} nodes): "
            "no experimental labels found; skipped regression metrics."
        )
    else:
        for label, m_mm, m_hyff in (
            (f"Edges ddG (N={edge_mm_metrics['n']}/{len(edge_records)} labelled)", edge_mm_metrics, edge_hyff_metrics),
            (
                f"MLE Nodes dG (N={node_mm_metrics['n']}/{len(common_nodes)} labelled)",
                node_mm_metrics,
                node_hyff_metrics,
            ),
        ):
            print(f"\n{label}:")
            if m_mm["n"] == 0:
                print("  No experimental labels available.")
                continue
            print(f"  {'Metric':<15} {'Classical MM':>14} {'+ HyFF':>14} {'Delta':>12}")
            for k, fmt in (
                ("rmse_kcal", ".3f"),
                ("mae_kcal", ".3f"),
                ("r2", ".3f"),
                ("pearson_r", ".3f"),
                ("spearman_rho", ".3f"),
                ("kendall_tau", ".3f"),
            ):
                v0, v1 = m_mm[k], m_hyff[k]
                print(f"  {k:<15} {v0:>14{fmt}} {v1:>14{fmt}} {v1 - v0:>+12{fmt}}")
    print(f"\nSaved: {edge_csv}\n       {node_csv}\n       {summary_json}")


if __name__ == "__main__":
    main()
