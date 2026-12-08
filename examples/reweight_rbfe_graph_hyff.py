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
import json
import os
import pickle
import time
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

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
    run_neq_endstate_correction,
)
from tmd.fe.mle import infer_node_vals_and_errs_networkx
from tmd.fe.utils import get_mol_experimental_value, read_sdf_mols_by_name
from tmd.ff import Forcefield


def compute_regression_metrics(pred: np.ndarray, exp: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, MUE-centered RMSE, R^2, Pearson r, Spearman rho, Kendall tau."""
    pred = np.asarray(pred, dtype=np.float64)
    exp = np.asarray(exp, dtype=np.float64)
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
            node_sources.setdefault(name_a, {"solvent": [], "complex": []})[leg].append(
                (edge_dir, 0.0, name_a, name_b)
            )
            node_sources.setdefault(name_b, {"solvent": [], "complex": []})[leg].append(
                (edge_dir, 1.0, name_a, name_b)
            )
    return node_sources


def _run_mle_on_edges(
    edge_records: list[dict[str, Any]],
    mols_by_name: dict[str, Chem.Mol],
    ddg_key: str,
    err_key: str,
    experimental_field: str,
    experimental_units: str,
) -> dict[str, dict[str, float]]:
    g = nx.DiGraph()
    for name, mol in mols_by_name.items():
        try:
            exp_dg = get_mol_experimental_value(mol, experimental_field, experimental_units) / KCAL_TO_KJ
            g.add_node(name, node_exp=exp_dg)
        except KeyError:
            pass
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
    out: dict[str, dict[str, float]] = {}
    for n, data in res.nodes(data=True):
        if "inferred_dg" in data and "node_exp" in data:
            out[n] = {
                "pred_dg": float(data["inferred_dg"]),
                "pred_dg_err": float(data["inferred_dg_stddev"]),
                "exp_dg": float(data["node_exp"]),
            }
    return out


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
    parser.add_argument("--device", default=None, help="PyTorch device")
    parser.add_argument("--n_switches", type=int, default=30, help="NEQ switches per (ligand, leg) endpoint")
    parser.add_argument("--n_steps", type=int, default=1000, help="MD steps per NEQ switch")
    parser.add_argument("--dt_fs", type=float, default=1.0, help="NEQ timestep in femtoseconds")
    parser.add_argument("--schedule", choices=["linear", "cosine"], default="linear", help="NEQ lambda schedule")
    parser.add_argument("--bidirectional", action="store_true", help="Bidirectional NEQ + Crooks BAR")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMP, help="Temperature in Kelvin")
    parser.add_argument("--seed", type=int, default=2025, help="Random seed")
    parser.add_argument("--experimental_field", default="kcal/mol experimental dG", help="SDF experimental dG property")
    parser.add_argument("--experimental_units", default="kcal/mol", choices=["kcal/mol", "kJ/mol", "uM", "nM"])
    parser.add_argument("--force_overwrite", action="store_true", help="Ignore cached per-node corrections")
    args = parser.parse_args()

    graph_dir = args.graph_dir.expanduser().resolve()
    mols_by_name = read_sdf_mols_by_name(graph_dir / "mols.sdf")
    with open(graph_dir / "edges.json") as fh:
        edges_data = json.load(fh)
    ff = Forcefield.load_from_file(graph_dir / "ff.py")

    node_sources = _collect_node_sources(graph_dir, edges_data)
    if not node_sources:
        raise RuntimeError(f"No completed edges with lambda0/lambda1 trajectories found in {graph_dir}")

    cache_path = graph_dir / f"hyff_node_corrections_{args.mode}_{args.model}_{args.stage2_model or 'none'}.json"
    node_corrs: dict[str, dict[str, Any]] = {}
    if cache_path.is_file() and not args.force_overwrite:
        with open(cache_path) as fh:
            node_corrs = json.load(fh)

    hyff_model = HyFFEnergyModel.from_hyff(args.model, device=args.device)
    stage2_model = (
        HyFFEnergyModel.from_hyff(args.stage2_model, device=args.device)
        if (args.mode == "two_stage" and args.stage2_model)
        else None
    )

    neq_params = NEQSwitchingParams(
        n_switches=args.n_switches,
        n_steps=args.n_steps,
        dt=args.dt_fs * 1e-3,
        temperature=args.temperature,
        schedule=args.schedule,
        seed=args.seed,
        bidirectional=args.bidirectional,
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
                raise RuntimeError(f"Missing {leg} trajectories for ligand {lig_name}")

            # Use the incident edge's trajectory and host_config (for direct mode, pool ligand coords across all incident edges!)
            t0 = time.perf_counter()
            if args.mode == "direct":
                pooled_lig_coords = []
                pooled_boxes = []
                for edge_dir, lamb, name_a, name_b in sources:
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
                # For NEQ (requires consistent host_config atom count), pick the first incident edge
                edge_dir, lamb, name_a, name_b = sources[0]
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
                real_mol, real_idxs = get_endstate_real_atom_idxs(
                    mols_by_name[name_a], mols_by_name[name_b], core, lamb, lig_idxs
                )
                res = run_neq_endstate_correction(
                    coords_nm=coords,
                    boxes_nm=boxes,
                    mol=real_mol,
                    ff=ff,
                    hyff_model=hyff_model,
                    host_config=hc,
                    real_atom_idxs=real_idxs,
                    neq_params=neq_params,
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
                json.dump(node_corrs, fh, indent=2)
            print(
                f"  [{idx}/{len(lig_names)}] {lig_name} ({leg}): "
                f"dG={res.dG_kcal:+.3f} +- {res.dG_err_kcal:.3f} kcal/mol, "
                f"ESS={res.ess:.1f}/{res.n_samples} ({took:.1f}s)"
            )

    # Assemble edge-level classical and HyFF-corrected predictions
    edge_records: list[dict[str, Any]] = []
    for edge in edges_data:
        name_a, name_b = edge["mol_a"], edge["mol_b"]
        edge_dir = graph_dir / f"{name_a}_{name_b}"
        solv_res_path = edge_dir / "solvent" / "results.npz"
        comp_res_path = edge_dir / "complex" / "results.npz"
        if not solv_res_path.is_file() or not comp_res_path.is_file():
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

        exp_a = get_mol_experimental_value(mols_by_name[name_a], args.experimental_field, args.experimental_units) / KCAL_TO_KJ
        exp_b = get_mol_experimental_value(mols_by_name[name_b], args.experimental_field, args.experimental_units) / KCAL_TO_KJ

        edge_records.append(
            {
                "mol_a": name_a,
                "mol_b": name_b,
                "exp_ddg_kcal": exp_b - exp_a,
                "mm_ddg_kcal": ddg_mm_kj / KCAL_TO_KJ,
                "mm_ddg_err_kcal": ddg_mm_err_kj / KCAL_TO_KJ,
                "hyff_corr_kcal": ddg_corr_kj / KCAL_TO_KJ,
                "hyff_corr_err_kcal": ddg_corr_err_kj / KCAL_TO_KJ,
                "hyff_ddg_kcal": ddg_hyff_kj / KCAL_TO_KJ,
                "hyff_ddg_err_kcal": ddg_hyff_err_kj / KCAL_TO_KJ,
            }
        )

    # Edge-level metrics
    exp_ddg = np.array([r["exp_ddg_kcal"] for r in edge_records])
    mm_ddg = np.array([r["mm_ddg_kcal"] for r in edge_records])
    hyff_ddg = np.array([r["hyff_ddg_kcal"] for r in edge_records])
    edge_mm_metrics = compute_regression_metrics(mm_ddg, exp_ddg)
    edge_hyff_metrics = compute_regression_metrics(hyff_ddg, exp_ddg)

    # MLE node-level metrics (classical vs HyFF)
    mle_mm = _run_mle_on_edges(
        edge_records, mols_by_name, "mm_ddg_kcal", "mm_ddg_err_kcal", args.experimental_field, args.experimental_units
    )
    mle_hyff = _run_mle_on_edges(
        edge_records,
        mols_by_name,
        "hyff_ddg_kcal",
        "hyff_ddg_err_kcal",
        args.experimental_field,
        args.experimental_units,
    )
    common_nodes = sorted(set(mle_mm.keys()) & set(mle_hyff.keys()))
    node_exp = np.array([mle_mm[n]["exp_dg"] for n in common_nodes])
    node_mm = np.array([mle_mm[n]["pred_dg"] for n in common_nodes])
    node_hyff = np.array([mle_hyff[n]["pred_dg"] for n in common_nodes])
    node_mm_metrics = compute_regression_metrics(node_mm, node_exp)
    node_hyff_metrics = compute_regression_metrics(node_hyff, node_exp)

    # Write CSVs and JSON summary
    tag = f"{args.mode}_{args.model}_{args.stage2_model or 'none'}"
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
                    mle_mm[n]["exp_dg"],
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
    for label, m_mm, m_hyff in (
        (f"Edges ddG (N={edge_mm_metrics['n']})", edge_mm_metrics, edge_hyff_metrics),
        (f"MLE Nodes dG (N={node_mm_metrics['n']})", node_mm_metrics, node_hyff_metrics),
    ):
        print(f"\n{label}:")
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
