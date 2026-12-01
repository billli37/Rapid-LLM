#!/usr/bin/env python3
"""One-shot reproduction of every Project 3 (block diffusion) result.

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt -r course/requirements-course.txt pytest
    python course/reproduce.py            # full run (~10 min on 4 cores)
    python course/reproduce.py --quick    # smoke test (~1-2 min)

Steps: (1) tests incl. head-batch fix and AR-equivalence of the neutral setting, (2) AR regression
check against the recorded baseline, (3) evaluation + case studies + validation -> course/*.json,
(4) figures -> course/figures/. See course/BLOCK_DIFFUSION_README.md for the output -> slide mapping.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def step(title, cmd):
    print(f"\n=== {title}\n$ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"FAILED: {title}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small subset of the sweeps")
    ap.add_argument("--skip-tests", action="store_true")
    args = ap.parse_args()
    py = sys.executable
    if not args.skip_tests:
        step("Unit + equivalence tests", [py, "-m", "pytest", "-q", "tests/test_block_diffusion_head_batch.py",
                                          "tests/test_block_diffusion_neutral.py", "tests/test_block_diffusion_config_validation.py"])
        step("AR baseline regression check (AR output must be byte-identical)", [py, "course/regress.py", "check"])
    step("Evaluation, case studies, validation", [py, "course/run_block_diffusion_eval.py"] + (["--quick"] if args.quick else []))
    step("Figures", [py, "course/make_plots.py"])
    print("\nAll done. Results: course/*.json, figures: course/figures/")


if __name__ == "__main__":
    main()
