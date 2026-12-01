"""Invalid block diffusion settings must fail loudly instead of silently dropping a partial block."""
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HW_CONFIG = PROJECT_ROOT / "configs" / "hardware-config" / "course_project" / "a100_80GB_1gpu.yaml"
MODEL_CONFIG = PROJECT_ROOT / "configs" / "model-config" / "course_project" / "Llama3.1-8B_inf.yaml"


def run(tmp_path, decode_len, block_size, refine_rounds):
    cfg = yaml.safe_load(MODEL_CONFIG.read_text())
    cfg["model_param"].update(global_batch_size=1, seq_len=512 + decode_len, decode_len=decode_len)
    cfg.setdefault("inference_param", {})
    cfg["inference_param"]["decode_schedule"] = "block_diffusion"
    cfg["inference_param"]["block_diffusion"] = {"block_size": block_size, "refine_rounds": refine_rounds}
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "run_perf.py"), "--hardware_config", str(HW_CONFIG), "--model_config", str(path)],
        cwd=tmp_path, capture_output=True, text=True,
    )


@pytest.mark.parametrize("decode_len,block_size", [(130, 8), (132, 8), (100, 16)])
def test_decode_len_not_multiple_of_block_size_is_rejected(tmp_path, decode_len, block_size):
    proc = run(tmp_path, decode_len, block_size, 4)
    assert proc.returncode != 0
    assert "must be divisible by block_diffusion.block_size" in proc.stderr


def test_negative_refine_rounds_rejected(tmp_path):
    proc = run(tmp_path, 64, 8, -1)
    assert proc.returncode != 0
    assert "refine_rounds must be >= 0" in proc.stderr
