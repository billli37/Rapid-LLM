"""Neutral case: block diffusion with block_size=1 and refine_rounds=0 is one model call per token,
so every output must be byte-identical to the normal autoregressive decode run.

(refine_rounds counts refinement calls *before* the extra KV-saving call, so R=0 is the neutral setting:
R+1 = 1 call per block.)
"""
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_PERF = PROJECT_ROOT / "run_perf.py"
HW_CONFIG = PROJECT_ROOT / "configs" / "hardware-config" / "course_project" / "a100_80GB_1gpu.yaml"
MODEL_CONFIG = PROJECT_ROOT / "configs" / "model-config" / "course_project" / "Llama3.1-8B_inf.yaml"


def run(tmp_path, name, batch, schedule):
    cfg = yaml.safe_load(MODEL_CONFIG.read_text())
    cfg["model_param"]["global_batch_size"] = batch
    cfg["model_param"]["seq_len"] = 512 + 64
    cfg["model_param"]["decode_len"] = 64
    if schedule == "block_diffusion":
        cfg.setdefault("inference_param", {})
        cfg["inference_param"]["decode_schedule"] = "block_diffusion"
        cfg["inference_param"]["block_diffusion"] = {"block_size": 1, "refine_rounds": 0}
    workdir = tmp_path / name
    workdir.mkdir()
    model_path = workdir / "model.yaml"
    model_path.write_text(yaml.safe_dump(cfg))
    proc = subprocess.run(
        [sys.executable, str(RUN_PERF), "--hardware_config", str(HW_CONFIG), "--model_config", str(model_path)],
        cwd=workdir, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    results = (workdir / "output" / "LLM" / "LLM_inference_results.txt").read_text()
    memory = (workdir / "output" / "LLM" / "memory-summary" / "memory_capacity_comparison.txt").read_text()
    lines = [l for l in proc.stdout.splitlines() if l.startswith(("[decode]", "[prefill]", "[kv-cache]"))]
    return results, memory, lines


@pytest.mark.parametrize("batch", [1, 16, 64])
def test_block_size_one_no_refinement_matches_ar(tmp_path, batch):
    ar = run(tmp_path, f"ar_{batch}", batch, "autoregressive")
    bd = run(tmp_path, f"bd_{batch}", batch, "block_diffusion")
    assert ar[0] == bd[0], "results file differs"
    assert ar[1] == bd[1], "memory summary differs"
    assert ar[2] == bd[2], "console timing lines differ"
