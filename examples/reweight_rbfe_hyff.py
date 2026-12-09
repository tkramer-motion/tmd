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

"""Post-process an RBFE edge directory with Classical FEP + HyFF End-State Reweighting.

Supports:
  * Tier 1A direct single-step reweighting (`--mode direct`)
  * Tier 1B GPU DLPack NEQ switching (`--mode neq`, optional `--bidirectional`)
  * Two-stage NEQ + single-step reweighting (`--mode two_stage --model moderato --stage2_model mol-pro`)
"""

import csv
import os
from argparse import ArgumentParser
from pathlib import Path

# Prevent JAX from preallocating GPU memory needed by PyTorch/HyFF
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from tmd.constants import DEFAULT_TEMP
from tmd.fe.hyff import HyFFEnergyModel
from tmd.fe.hyff_reweighting import NEQSwitchingParams, reweight_rbfe_edge_directory


def main() -> None:
    parser = ArgumentParser(description="Apply HyFF end-state reweighting (Tier 1A/1B) to an RBFE edge directory")
    parser.add_argument(
        "--edge_dir", type=Path, required=True, help="RBFE edge directory containing solvent/ and complex/"
    )
    parser.add_argument(
        "--mode",
        choices=["direct", "neq", "two_stage"],
        default="neq",
        help="Reweighting mode: direct (Tier 1A), neq (Tier 1B), or two_stage (NEQ -> Stage 2 reweight)",
    )
    parser.add_argument(
        "--model", default="moderato", help="Primary HyFF model name (e.g. mol-flash, moderato, mol-pro)"
    )
    parser.add_argument(
        "--stage2_model",
        default=None,
        help="Optional Stage 2 HyFF model name for two_stage mode (e.g. mol-pro, largo)",
    )
    parser.add_argument(
        "--long_range", default=None, help="Optional HyFF long_range mode (e.g. 'native' or 'auto' for largo)"
    )
    parser.add_argument("--device", default=None, help="PyTorch device (default: cuda if available else cpu)")
    parser.add_argument("--n_switches", type=int, default=100, help="Number of NEQ switches per endpoint")
    parser.add_argument("--n_steps", type=int, default=2000, help="Number of MD steps per NEQ switch")
    parser.add_argument("--dt_fs", type=float, default=1.5, help="NEQ timestep in femtoseconds")
    parser.add_argument("--schedule", choices=["linear", "cosine"], default="cosine", help="NEQ lambda schedule")
    parser.add_argument("--bidirectional", action="store_true", help="Run bidirectional NEQ + Crooks BAR")
    parser.add_argument("--no_hmr", action="store_true", help="Disable Hydrogen Mass Repartitioning during NEQ")
    parser.add_argument("--no_barostat", action="store_true", help="Disable MonteCarloBarostat during NEQ")
    parser.add_argument("--stage2_neq_steps", type=int, default=150, help="Adaptive Stage-2 NEQ steps on ESS collapse")
    parser.add_argument(
        "--no_stage2_adaptive_neq", action="store_true", help="Disable adaptive Stage-2 NEQ fallback on low ESS"
    )
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMP, help="Temperature in Kelvin")
    parser.add_argument("--seed", type=int, default=2025, help="Random seed")
    args = parser.parse_args()

    hyff_model = HyFFEnergyModel.from_hyff(args.model, device=args.device, long_range=args.long_range)
    stage2_model = (
        HyFFEnergyModel.from_hyff(args.stage2_model, device=args.device, long_range=args.long_range)
        if args.stage2_model is not None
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
        use_hmr=not args.no_hmr,
        use_barostat=not args.no_barostat,
        stage2_adaptive_neq=not args.no_stage2_adaptive_neq,
        stage2_neq_steps=args.stage2_neq_steps,
    )

    result = reweight_rbfe_edge_directory(
        edge_dir=args.edge_dir,
        hyff_model=hyff_model,
        mode=args.mode,
        stage2_model=stage2_model,
        neq_params=neq_params,
        temperature=args.temperature,
    )

    print(
        f"Classical MM ddG : {result.ddG_mm_kcal:+.3f} +- {result.ddG_mm_err_kj / 4.184:.3f} kcal/mol\n"
        f"HyFF correction  : {result.ddG_corr_kcal:+.3f} +- {result.ddG_corr_err_kj / 4.184:.3f} kcal/mol\n"
        f"HyFF-corrected   : {result.ddG_hyff_kcal:+.3f} +- {result.ddG_hyff_err_kcal:.3f} kcal/mol\n"
        f"Reliable overlap : {result.all_endpoints_reliable} "
        f"(ESS: solvA={result.solvent_a.ess:.1f}, solvB={result.solvent_b.ess:.1f}, "
        f"compA={result.complex_a.ess:.1f}, compB={result.complex_b.ess:.1f})"
    )

    csv_path = args.edge_dir / "ddg_hyff_results.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "mode",
                "model",
                "stage2_model",
                "mm_ddg_kcal",
                "hyff_corr_kcal",
                "hyff_ddg_kcal",
                "hyff_ddg_err_kcal",
                "ess_solvent_a",
                "ess_solvent_b",
                "ess_complex_a",
                "ess_complex_b",
                "psis_k_solvent_a",
                "psis_k_solvent_b",
                "psis_k_complex_a",
                "psis_k_complex_b",
                "all_endpoints_reliable",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "mode": args.mode,
                "model": args.model,
                "stage2_model": args.stage2_model or "",
                "mm_ddg_kcal": result.ddG_mm_kcal,
                "hyff_corr_kcal": result.ddG_corr_kcal,
                "hyff_ddg_kcal": result.ddG_hyff_kcal,
                "hyff_ddg_err_kcal": result.ddG_hyff_err_kcal,
                "ess_solvent_a": result.solvent_a.ess,
                "ess_solvent_b": result.solvent_b.ess,
                "ess_complex_a": result.complex_a.ess,
                "ess_complex_b": result.complex_b.ess,
                "psis_k_solvent_a": result.solvent_a.psis_k,
                "psis_k_solvent_b": result.solvent_b.psis_k,
                "psis_k_complex_a": result.complex_a.psis_k,
                "psis_k_complex_b": result.complex_b.psis_k,
                "all_endpoints_reliable": result.all_endpoints_reliable,
            }
        )


if __name__ == "__main__":
    main()
