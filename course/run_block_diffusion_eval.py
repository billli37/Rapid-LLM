#!/usr/bin/env python3
"""
Block diffusion evaluation suite (ECE 201C, Project 3).

Everything the report and slides use is generated here, as JSON files in course/:

  required_evaluation_results.json  Block diffusion (b=8, R=4) vs AR: B in {1,16,64}, S=512, O in {128,256}
  case_study_param_sweep.json       (b, R) x batch grid: where block diffusion helps / stops helping
  case_study_context_sweep.json     prompt length S x batch (only batches that fit in 80 GB)
  case_study_batch_scaling.json     batch scaling and the memory-bound -> compute-bound crossover
  case_study_hardware.json          A100 vs H100 (course-provided hardware configs, unmodified)
  validation_checks.json            analytic cross-checks of the simulator (call counts, FLOPs, roofline)

Every simulation runs in its own temporary working directory, so nothing is written into the repo
except the JSON files above, and independent runs execute in parallel
(RAPID_EVAL_WORKERS, default min(8, #cores)).

Usage:
  python course/run_block_diffusion_eval.py            # full suite
  python course/run_block_diffusion_eval.py --quick    # small subset, for smoke-testing the pipeline
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(REPO_ROOT, "course")
PYTHON = sys.executable
RUN_PERF = os.path.join(REPO_ROOT, "run_perf.py")

HW_A100 = os.path.join(REPO_ROOT, "configs/hardware-config/course_project/a100_80GB_1gpu.yaml")
HW_H100 = os.path.join(REPO_ROOT, "configs/hardware-config/course_project/H100_SXM5_80GB.yaml")
BASE_MODEL_CONFIG = os.path.join(REPO_ROOT, "configs/model-config/course_project/Llama3.1-8B_inf.yaml")

GPU_CAPACITY_GIB = 80.0
WORKERS = int(os.environ.get("RAPID_EVAL_WORKERS", min(8, os.cpu_count() or 1)))

# Llama-3.1-8B shape (for the analytic FLOP model)
H, L, I, V = 4096, 32, 14336, 128256
LINEAR_FLOPS_PER_TOKEN_PER_LAYER = 5 * H**2 + 6 * H * I  # QKV+O (GQA, 8 KV heads) and SwiGLU FFN


def parse_run_output(stdout, results_text, memory_text):
    data = {}
    for key, pat in [
        ("total_time_s", r"Inference Time for batch:\s+([0-9.]+)s"),
        ("prefill_time_s", r"Prefill Time:\s+([0-9.]+)s"),
        ("decode_time_s", r"Decode Time:\s+([0-9.]+)s"),
        ("ttft_s", r"Time to First Token:\s+([0-9.]+)s"),
    ]:
        m = re.search(pat, results_text)
        if m:
            data[key] = float(m.group(1))
    m = re.search(r"Aggregate Decode Throughput Tok/s[^:]*:\s+start=([0-9.]+),\s+mid\([^)]+\)=([0-9.]+),\s+end=([0-9.]+)", results_text)
    if m:
        data["throughput_start"], data["throughput_mid"], data["throughput_end"] = (float(m.group(i)) for i in (1, 2, 3))
    for key, pat in [
        ("prefill_peak_mem_gib", r"Prefill peak memory usage \(per gpu\):\s+([0-9.]+)\s+GiB"),
        ("decode_peak_mem_gib", r"Final decode peak memory usage \(per gpu\):\s+([0-9.]+)\s+GiB"),
        ("max_peak_mem_gib", r"Max peak memory usage \(per gpu\):\s+([0-9.]+)\s+GiB"),
        ("headroom_gib", r"Remaining memory headroom:\s+(-?[0-9.]+)\s+GiB"),
    ]:
        m = re.search(pat, memory_text)
        if m:
            data[key] = float(m.group(1))

    unit = {"TiB": 1024.0, "GiB": 1.0, "MiB": 1 / 1024.0, "KiB": 1 / (1024.0 * 1024.0)}
    m = re.search(r"\[kv-cache\] prefill_store=([0-9.]+)\s*(\w+),\s+decode_store=([0-9.]+)\s*(\w+),\s+decode_fetch=([0-9.]+)\s*(\w+)", stdout)
    if m:
        data["kv_prefill_store_gib"] = float(m.group(1)) * unit.get(m.group(2), 1.0)
        data["kv_decode_store_gib"] = float(m.group(3)) * unit.get(m.group(4), 1.0)
        data["kv_decode_fetch_gib"] = float(m.group(5)) * unit.get(m.group(6), 1.0)
    return data


def analytic_flops(B, S, O, schedule, b, R):
    """FLOPs of one request batch from first principles (independent of the simulator)."""
    prefill = (B * S * L * LINEAR_FLOPS_PER_TOKEN_PER_LAYER + B * L * H * S**2 + 2 * B * S * H * V)
    if schedule == "block_diffusion":
        n_blocks, passes = O // b, R + 1
        ctx = sum(b * (S + (k + 1) * b) for k in range(n_blocks))
        decode = (passes * B * O * L * LINEAR_FLOPS_PER_TOKEN_PER_LAYER
                  + passes * 4 * B * L * H * ctx
                  + passes * 2 * B * O * H * V)
    else:
        ctx = sum(S + i for i in range(O))
        decode = (B * O * L * LINEAR_FLOPS_PER_TOKEN_PER_LAYER + 4 * B * L * H * ctx + 2 * B * O * H * V)
    return prefill, decode


CACHE_DIR = os.environ.get("RAPID_EVAL_CACHE", os.path.join(REPO_ROOT, ".eval_cache"))


def run_model_sim(hw, B, S, O, schedule="autoregressive", b=1, R=0):
    """Cached wrapper: an interrupted suite resumes where it stopped. Delete .eval_cache/ to force a clean run."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{os.path.basename(hw)}_B{B}_S{S}_O{O}_{schedule}_b{b}_R{R}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    res = _simulate(hw, B, S, O, schedule, b, R)
    if res is not None:
        with open(path, "w") as f:
            json.dump(res, f)
    return res


def _simulate(hw, B, S, O, schedule, b, R):
    with open(BASE_MODEL_CONFIG) as f:
        cfg = yaml.safe_load(f)
    cfg["model_param"]["global_batch_size"] = B
    cfg["model_param"]["seq_len"] = S + O
    cfg["model_param"]["decode_len"] = O
    if schedule == "block_diffusion":
        cfg.setdefault("inference_param", {})
        cfg["inference_param"]["decode_schedule"] = "block_diffusion"
        cfg["inference_param"]["block_diffusion"] = {"block_size": b, "refine_rounds": R}

    with tempfile.TemporaryDirectory(prefix="rapid_eval_") as work:
        model_path = os.path.join(work, "model.yaml")
        with open(model_path, "w") as f:
            yaml.safe_dump(cfg, f)
        proc = subprocess.run(
            [PYTHON, RUN_PERF, "--hardware_config", hw, "--model_config", model_path],
            cwd=work, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"[error] B={B} S={S} O={O} {schedule} b={b} R={R}: {proc.stderr[-400:]}", file=sys.stderr)
            return None
        with open(os.path.join(work, "output", "LLM", "LLM_inference_results.txt")) as f:
            results_text = f.read()
        with open(os.path.join(work, "output", "LLM", "memory-summary", "memory_capacity_comparison.txt")) as f:
            memory_text = f.read()

    m = parse_run_output(proc.stdout, results_text, memory_text)
    m.update(batch_size=B, prompt_len=S, output_len=O, decode_schedule=schedule, block_size=b, refine_rounds=R,
             hardware=os.path.basename(hw))
    decode_calls = (O // b) * (R + 1) if schedule == "block_diffusion" else O
    m.update(prefill_calls=1, decode_calls=decode_calls, total_calls=1 + decode_calls)
    pf, dc = analytic_flops(B, S, O, schedule, b, R)
    m.update(prefill_tflops=pf / 1e12, decode_tflops=dc / 1e12, total_tflops=(pf + dc) / 1e12)
    m["fits_80gb"] = m.get("max_peak_mem_gib", 0.0) <= GPU_CAPACITY_GIB
    return m


class Runner:
    """Runs simulations in parallel and de-duplicates identical requests."""

    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=WORKERS)
        self.futures = {}

    def submit(self, hw, B, S, O, schedule="autoregressive", b=1, R=0):
        key = (hw, B, S, O, schedule, b if schedule == "block_diffusion" else 1, R if schedule == "block_diffusion" else 0)
        if key not in self.futures:
            self.futures[key] = self.pool.submit(run_model_sim, *key)
        return self.futures[key]


def ratio(a, b):
    return round(a / b, 3) if a and b else None


def compare(ar, bd):
    return {
        "speedup_total": ratio(ar["total_time_s"], bd["total_time_s"]),
        "speedup_decode": ratio(ar["decode_time_s"], bd["decode_time_s"]),
        "call_reduction_pct": round((1 - bd["total_calls"] / ar["total_calls"]) * 100, 1),
        "kv_reduction_pct": round((1 - bd["kv_decode_fetch_gib"] / ar["kv_decode_fetch_gib"]) * 100, 1),
        "decode_flops_ratio": round(bd["decode_tflops"] / ar["decode_tflops"], 2),
        "decode_peak_mem_delta_gib": round(bd["decode_peak_mem_gib"] - ar["decode_peak_mem_gib"], 3),
    }


def dump(name, obj):
    path = os.path.join(OUT_DIR, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    print(f"  wrote course/{name}")


def study_required(run, quick):
    batches, outputs = ([1, 16], [128]) if quick else ([1, 16, 64], [128, 256])
    jobs = [(B, O, run.submit(HW_A100, B, 512, O), run.submit(HW_A100, B, 512, O, "block_diffusion", 8, 4))
            for B in batches for O in outputs]
    out = []
    for B, O, fa, fb in jobs:
        ar, bd = fa.result(), fb.result()
        out.append({"batch_size": B, "prompt_len": 512, "output_len": O, "ar": ar, "bd": bd, **compare(ar, bd)})
    dump("required_evaluation_results.json", out)


def study_param_grid(run, quick):
    S, O = 512, 128
    batches = [1, 16] if quick else [1, 8, 16, 32, 64]
    pairs = [(4, 2), (8, 2), (8, 4), (16, 2), (16, 4), (16, 8), (32, 2), (32, 4), (32, 8)]
    if quick:
        pairs = [(8, 4), (16, 4)]
    ar_f = {B: run.submit(HW_A100, B, S, O) for B in batches}
    grid_f = [(b, R, B, run.submit(HW_A100, B, S, O, "block_diffusion", b, R)) for b, R in pairs for B in batches]
    ar = {B: f.result() for B, f in ar_f.items()}
    grid = []
    for b, R, B, f in grid_f:
        bd = f.result()
        grid.append({"block_size": b, "refine_rounds": R, "batch_size": B,
                     "passes_per_token": round((R + 1) / b, 4), "bd": bd, **compare(ar[B], bd)})
    dump("case_study_param_sweep.json",
         {"prompt_len": S, "output_len": O, "ar_baselines": {str(B): r for B, r in ar.items()}, "grid": grid})


def study_context(run, quick):
    O = 128
    plan = {512: [1, 8, 32], 2048: [1, 8, 32], 8192: [1, 8], 32768: [1]}
    if quick:
        plan = {512: [1], 2048: [1]}
    jobs = [(S, B, run.submit(HW_A100, B, S, O), run.submit(HW_A100, B, S, O, "block_diffusion", 8, 4))
            for S, Bs in plan.items() for B in Bs]
    out = []
    for S, B, fa, fb in jobs:
        ar, bd = fa.result(), fb.result()
        out.append({"prompt_len": S, "batch_size": B, "ar": ar, "bd": bd, **compare(ar, bd)})
    dump("case_study_context_sweep.json", out)


def study_batch(run, quick):
    S, O = 512, 128
    batches = [1, 16] if quick else [1, 8, 16, 32, 64, 128]
    jobs = [(B, run.submit(HW_A100, B, S, O), run.submit(HW_A100, B, S, O, "block_diffusion", 8, 4)) for B in batches]
    out = []
    for B, fa, fb in jobs:
        ar, bd = fa.result(), fb.result()
        out.append({"batch_size": B, "ar": ar, "bd": bd, **compare(ar, bd),
                    "ar_tok_s": ar.get("throughput_mid"), "bd_tok_s": bd.get("throughput_mid")})
    dump("case_study_batch_scaling.json", out)


def study_hardware(run, quick):
    S, O = 512, 128
    batches = [1, 16] if quick else [1, 8, 16, 32, 64, 128]
    jobs = []
    for hw in (HW_A100, HW_H100):
        for B in batches:
            jobs.append((hw, B, run.submit(hw, B, S, O), run.submit(hw, B, S, O, "block_diffusion", 8, 4)))
    out = []
    for hw, B, fa, fb in jobs:
        ar, bd = fa.result(), fb.result()
        out.append({"hardware": os.path.basename(hw), "batch_size": B, "ar": ar, "bd": bd, **compare(ar, bd)})
    dump("case_study_hardware.json", out)


def study_passes(run, quick):
    """Speedup vs passes per block (R+1), a proxy for early stopping: fewer average passes = more aggressive stopping."""
    S, O = 512, 128
    batches = [1, 16] if quick else [1, 16, 32, 64]
    cfgs = [(8, 0), (8, 2)] if quick else [(b, R) for b in (8, 32) for R in (0, 1, 2, 3, 4)]
    ar = {B: run.submit(HW_A100, B, S, O) for B in batches}
    jobs = [(b, R, B, run.submit(HW_A100, B, S, O, "block_diffusion", b, R)) for b, R in cfgs for B in batches]
    rows = [{"block_size": b, "refine_rounds": R, "passes_per_block": R + 1, "batch_size": B,
             "speedup_total": ratio(ar[B].result()["total_time_s"], f.result()["total_time_s"])} for b, R, B, f in jobs]
    dump("case_study_passes.json", {"prompt_len": S, "output_len": O, "rows": rows})


def study_published(run, quick):
    """Compare with Fast-dLLM v2 (arXiv 2509.26328): block size 32, confidence-threshold early stopping,
    7B model, GSM8K; reported speedup over AR at batch 64 is up to 1.5x (A100) and 1.8x (H100).
    Early stopping means far fewer than R+1 passes per block, so we sweep R in {0,1,2} (1-3 passes) at b=32."""
    published = {"a100_80GB_1gpu.yaml": 1.5, "H100_SXM5_80GB.yaml": 1.8}
    rows = []
    for hw in ([HW_A100] if quick else [HW_A100, HW_H100]):
        ar = run.submit(hw, 64, 512, 128).result()
        for R in (0, 1, 2):
            bd = run.submit(hw, 64, 512, 128, "block_diffusion", 32, R).result()
            rows.append({"hardware": os.path.basename(hw), "batch_size": 64, "block_size": 32, "refine_rounds": R,
                         "passes_per_block": R + 1, "sim_speedup": ratio(ar["total_time_s"], bd["total_time_s"]),
                         "published_speedup_up_to": published[os.path.basename(hw)]})
    dump("validation_published.json", {"source": "Fast-dLLM v2, arXiv:2509.26328 (batch-size study, 7B, A100/H100, batch 64)",
                                       "note": "Published runs use dynamic early stopping and a different (Qwen2.5-7B-based) model; "
                                               "the simulator uses a fixed number of passes per block.", "rows": rows})


def study_validation(run, quick):
    """Analytic cross-checks that do not depend on the simulator's own bookkeeping."""
    checks = []
    # 1. Call counts: block diffusion makes (O/b)*(R+1) decode calls; AR makes O.
    for b, R, O in [(8, 4, 128), (8, 4, 256), (16, 2, 128), (32, 8, 128)]:
        res = run.submit(HW_A100, 1, 512, O, "block_diffusion", b, R).result()
        expected = (O // b) * (R + 1)
        checks.append({"check": "decode_calls", "b": b, "R": R, "O": O, "expected": expected,
                       "simulated": res["decode_calls"], "pass": res["decode_calls"] == expected})
    # 2. B=1 is memory-bound: simulated decode time per call vs. weights+KV traffic at HBM bandwidth.
    #    (A100-80GB spec: 2.039 TB/s HBM, 312 TFLOPS bf16 dense; weights ~15.0 GiB incl. embeddings/head.)
    weights_gib = 14.96
    for sched, b, R in [("autoregressive", 1, 0), ("block_diffusion", 8, 4)]:
        res = run.submit(HW_A100, 1, 512, 128, sched, b, R).result()
        calls = res["decode_calls"]
        traffic_gib = weights_gib * calls + res["kv_decode_fetch_gib"]
        t_mem = traffic_gib * 2**30 / 2.039e12
        t_cmp = res["decode_tflops"] * 1e12 / 312e12
        lower = max(t_mem, t_cmp)
        checks.append({"check": "roofline_decode_B1", "schedule": sched, "simulated_decode_s": res["decode_time_s"],
                       "roofline_lower_bound_s": round(lower, 4), "memory_s": round(t_mem, 4), "compute_s": round(t_cmp, 4),
                       "efficiency_vs_roofline": round(lower / res["decode_time_s"], 3),
                       "pass": 0.4 <= lower / res["decode_time_s"] <= 1.0})
    # 3. Large batch: the simulated decode time should sit close to the max(compute, memory) roofline.
    ar = run.submit(HW_A100, 128, 512, 128).result()
    bd = run.submit(HW_A100, 128, 512, 128, "block_diffusion", 8, 4).result()
    for name, res in [("autoregressive", ar), ("block_diffusion", bd)]:
        t_cmp = res["decode_tflops"] * 1e12 / 312e12
        t_mem = (weights_gib * res["decode_calls"] + res["kv_decode_fetch_gib"]) * 2**30 / 2.039e12
        lower = max(t_cmp, t_mem)
        checks.append({"check": "roofline_decode_B128", "schedule": name, "simulated_decode_s": res["decode_time_s"],
                       "compute_s": round(t_cmp, 4), "memory_s": round(t_mem, 4),
                       "bound": "compute" if t_cmp > t_mem else "memory",
                       "efficiency_vs_roofline": round(lower / res["decode_time_s"], 3),
                       "pass": 0.4 <= lower / res["decode_time_s"] <= 1.0})
    # 4. FLOPs ratio: block diffusion does (R+1)x the linear FLOPs per token.
    checks.append({"check": "flops_ratio_B128", "expected_about": 5.0,
                   "analytic_ratio": round(bd["decode_tflops"] / ar["decode_tflops"], 2),
                   "pass": 4.5 <= bd["decode_tflops"] / ar["decode_tflops"] <= 5.5})
    dump("validation_checks.json", {"checks": checks, "all_pass": all(c["pass"] for c in checks)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small subset for smoke-testing")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Block diffusion evaluation ({'quick' if args.quick else 'full'}), {WORKERS} parallel workers")
    run = Runner()
    # Queue everything first so the pool stays busy, then collect each study in order.
    for name, fn in [("required evaluation", study_required), ("(b,R) x batch grid", study_param_grid),
                     ("context sweep", study_context), ("batch scaling", study_batch),
                     ("hardware what-if", study_hardware), ("validation checks", study_validation),
                     ("published-data comparison", study_published),
                     ("passes-per-block sweep", study_passes)]:
        print(f"* {name}")
        fn(run, args.quick)
    print("Done.")


if __name__ == "__main__":
    main()
