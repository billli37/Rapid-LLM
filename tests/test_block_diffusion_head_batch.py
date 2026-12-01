"""Output-head (linear_softmax) pricing in multi-token decode calls.

single_gpu_gemm_forward prices a 4-D (batch, m, k, n) non-attention GEMM using m only. The decode head
must therefore see the batch folded into the row dimension when a call carries q > 1 tokens per
sequence (block diffusion), while q == 1 (autoregressive decode) must stay exactly as before.
"""
from pathlib import Path

import pytest

import config
from inference_timing import TimeCalculationLLMInference

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HW_CONFIG_PATH = PROJECT_ROOT / "configs" / "hardware-config" / "course_project" / "a100_80GB_1gpu.yaml"
MODEL_CONFIG_PATH = PROJECT_ROOT / "configs" / "model-config" / "course_project" / "Llama3.1-8B_inf.yaml"
SEQ = 512


@pytest.fixture(scope="module")
def tc():
    hw = config.parse_config(str(HW_CONFIG_PATH), config_type="hardware")
    model = config.parse_config(str(MODEL_CONFIG_PATH), config_type="LLM")
    return TimeCalculationLLMInference(hw, model, "LLM")


def head_time(tc, batch, q):
    timings, _ = tc._build_decode_transformer_results(
        batch_size=batch, total_seq_len=SEQ, use_moe_layer=False, query_tokens=q
    )
    return timings["linear_softmax"].forward.compute_time


def old_unfolded_head_time(tc, batch, q):
    """What the head cost before the fix: 4-D shape, batch dropped by the GEMM pricing."""
    return tc.get_linear_softmax_f((batch, q, tc.hidden_dim, tc.vocab_size))[0]


def folded_head_time(tc, batch, q):
    return tc.get_linear_softmax_f((1, batch * q, tc.hidden_dim, tc.vocab_size))[0]


@pytest.mark.parametrize("batch", [1, 16, 64, 256])
def test_q1_decode_head_is_unchanged(tc, batch):
    """AR decode (q=1) must keep the original shape, so baselines stay bit-identical."""
    assert head_time(tc, batch, 1) == old_unfolded_head_time(tc, batch, 1)


@pytest.mark.parametrize("q", [2, 4, 8, 16, 32])
def test_batch_one_is_unchanged(tc, q):
    """With B=1 folding is a no-op: (1, q, ...) and (1, 1*q, ...) are the same shape."""
    assert head_time(tc, 1, q) == old_unfolded_head_time(tc, 1, q)


@pytest.mark.parametrize("batch,q", [(16, 8), (64, 8), (64, 16), (64, 32)])
def test_multi_token_head_uses_all_rows(tc, batch, q):
    """For q>1 and B>1 the head is priced for B*q rows."""
    assert head_time(tc, batch, q) == folded_head_time(tc, batch, q)
    assert head_time(tc, batch, q) >= old_unfolded_head_time(tc, batch, q)


def test_large_batch_block_head_is_compute_bound(tc):
    """At B=64, q=8 (512 rows) the head GEMM is compute-bound on an A100: well above the 8-row price."""
    fixed = head_time(tc, 64, 8)
    assert fixed > 2.0 * old_unfolded_head_time(tc, 64, 8)


@pytest.mark.parametrize("q", [2, 8])
def test_head_time_is_monotone_in_batch(tc, q):
    times = [head_time(tc, b, q) for b in (1, 4, 16, 64, 128)]
    assert times == sorted(times)
