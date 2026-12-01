# ECE 201C Project 3: Block diffusion decoding in RAPID-LLM

Llama-3.1-8B on one A100-80GB (course config), RAPID-LLM roofline simulator. Block diffusion (BD) emits `b`
tokens per block using `R` refinement calls plus 1 KV-saving call (`R+1` calls/block, each processing `b`
query positions). The neutral setting `b=1, R=0` is exactly autoregressive (AR) decoding.

## Setup and one-shot reproduction
```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r course/requirements-course.txt pytest
python course/reproduce.py            # tests, AR regression check, all studies, figures
python course/reproduce.py --quick    # smoke test
```
Simulations run in temporary directories and in parallel (`RAPID_EVAL_WORKERS`, default min(8, cores)).
Finished runs are cached in `.eval_cache/` (git-ignored) so an interrupted run resumes; delete it for a clean run.

A single BD run: set under `inference_param` in the model config
```yaml
decode_schedule: block_diffusion
block_diffusion: {block_size: 8, refine_rounds: 4}
```
and run `python run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml --model_config <cfg>`.

## Code changes
- `inference_timing.py`: **output-head batch fix.** The LM-head GEMM was built as 4-D `(batch, q, H, V)` and
  `single_gpu_gemm_forward` prices non-attention GEMMs from `m` only, so with `q>1` the head was charged for
  `q` rows instead of `batch*q` (BD looked ~3% too fast at B=64). Fixed for `q>1` by folding batch into rows;
  `q==1` (AR) keeps the original shape, so AR output is byte-identical (`course/regress.py check`).
- `tests/test_block_diffusion_config_validation.py` (4 tests): `decode_len` not divisible by `block_size`, or negative `refine_rounds`, is rejected with a clear error (existing config check) rather than silently dropping a partial block.
- `tests/test_block_diffusion_head_batch.py` (16 tests), `tests/test_block_diffusion_neutral.py` (3 tests:
  `b=1,R=0` equals AR for result files, memory summary and console output at B=1/16/64).

## Output -> slide mapping
| File | Content |
|---|---|
| `course/required_evaluation_results.json`, `figures/fig1_required_total_time.png` | Required evaluation: b=8, R=4, B in {1,16,64}, S=512, O in {128,256}: total time, model calls, peak memory, KV traffic, FLOPs |
| `course/case_study_param_sweep.json`, `fig3_param_sweep_heatmap.png` | (b,R) x batch grid |
| `course/case_study_batch_scaling.json`, `case_study_hardware.json`, `fig2_batch_scaling_hardware.png` | Batch scaling and A100 vs H100 what-if (unmodified course hardware configs) |
| `course/case_study_context_sweep.json`, `fig4_context_sweep.png` | Prompt length 512..32K x batch |
| `course/case_study_passes.json`, `fig5_passes_per_block.png` | Speedup vs passes per block (R+1), a proxy for confidence-based early stopping |
| `course/validation_checks.json` | Analytic validation (call counts, roofline bounds, FLOP ratio) |
| `course/validation_published.json` | Comparison with published Fast-dLLM v2 speedups (batch 64, A100/H100) |

## Key findings (after the head fix)
- b=8, R=4, S=512, O=128: speedup over AR is 1.57x (B=1), 1.24x (B=16), 0.79x (B=64); O=256 gives the same picture.
  Model calls drop 37% (129 -> 81), decode KV fetch drops ~38%, but decode FLOPs are 5x (R+1).
- BD wins while decode is memory-bound (weights re-read once per call); the break-even is B~32 for (8,4) on A100 and
  moves later with fewer refinement rounds or larger blocks, and with H100 (higher compute/bandwidth balance).
- Overall peak memory is identical for AR and BD because prefill sets the max; decode peak differs by 0-0.11 GiB.
- Long prompts shrink the win (KV traffic dominates and BD saves only call count); S=32K, B=1 gives 1.09x.

## Validation and limitations
- Decode-call count matches `(O/b)(R+1)` exactly; BD/AR decode FLOP ratio is 5.0 as expected; simulated decode time sits
  within 0.48-0.66x of the max(compute, memory) roofline at B=1 and B=128 (see `validation_checks.json`).
- **Published data (Fast-dLLM v2, arXiv:2509.26328):** a block-32 diffusion model with confidence-threshold early stopping
  reports up to 1.5x (A100) and 1.8x (H100) over AR at batch 64 (7B, GSM8K). In our simulator (b=32, B=64) 1 pass/block gives
  1.59x (A100) / 2.08x (H100), 2 passes give 1.22x / 1.54x. So the published numbers correspond to ~1.1 (A100) and ~1.4 (H100)
  effective passes per block, i.e. early stopping removes most refinement rounds, and the H100 > A100 ordering matches.
  Caveats: different model (Qwen2.5-7B-based), their own kernels/caching, and a dynamic rather than fixed schedule.
  Our fixed R=4 results therefore show the pessimistic end: b=8, R=4 loses to AR at B=64 (0.79x) but b=32 with 1-2 passes wins.
- RAPID-LLM's own A100 inference validation reports ~9.8% MAPE (arXiv 2512.19606).
- The schedule is fixed (`R` rounds per block); real block-diffusion models use confidence-based early stopping, so
  these numbers are an upper bound on cost for a given `R`. No quality (accuracy) model is included.
