"""Command line entry point: python -m signalling --out OUT_ROOT [--stage a|b|both]."""

import argparse
import dataclasses
import os

from .config import StageAConfig, StageBConfig
from .io_utils import make_run_dir
from .plotting import plot_stage_a, plot_stage_b
from .stage_a import run_stage_a
from .stage_b import run_stage_b

# Small sizes for a fast end-to-end check of the pipeline.
QUICK_A = dict(n_generations=20, n_seeds=2, pop_size=40, n_elite=4, n_scenes=200,
               n_eval_scenes=1000)
QUICK_B = dict(n_rounds=1000, n_runs=2, n_alignment_scenes=1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="root folder for results")
    parser.add_argument("--name", help="run folder name (default: timestamp)")
    parser.add_argument("--stage", choices=["a", "b", "both"], default="both")
    parser.add_argument("--stage-a-dir", help="existing Stage A folder (for --stage b)")
    parser.add_argument("--quick", action="store_true", help="tiny sizes, for testing")
    args = parser.parse_args()

    run_dir = make_run_dir(args.out, args.name)
    cfg_a = StageAConfig(**(QUICK_A if args.quick else {}))
    cfg_b = StageBConfig(**(QUICK_B if args.quick else {}))
    print(f"results -> {run_dir}")

    stage_a_dir = args.stage_a_dir or os.path.join(run_dir, "stage_a")
    if args.stage in ("a", "both"):
        plot_stage_a(run_stage_a(cfg_a, stage_a_dir), stage_a_dir)
    if args.stage in ("b", "both"):
        stage_b_dir = os.path.join(run_dir, "stage_b")
        plot_stage_b(run_stage_b(cfg_b, stage_b_dir, stage_a_dir), stage_b_dir)


if __name__ == "__main__":
    main()
