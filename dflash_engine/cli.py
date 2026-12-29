"""Unified CLI entry point for DFlash Engine (`python -m dflash_engine <command>`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .adaptive.simulator import run_adaptive_policy_sweep
from .audit import audit_run
from .datasets import load_cohort
from .profiling.nsys_analyzer import analyze_nsys_csv
from .speedrun.kernels import self_check_kernels
from .vllm_integration.serving_bench import benchmark_openai_server
from .vllm_integration.upstream_audit import export_audit_summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="dflash_engine",
        description="DFlash Engine: bottleneck elimination, adaptive block sizing, and auditing for DFlash.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sim = sub.add_parser("adaptive-sim", help="Run coupled trace-driven adaptive block-size policy sweep.")
    p_sim.add_argument("--hardware", default="h200_sxm", choices=["h200_sxm", "h100_sxm", "a6000", "m1_pro"])
    p_sim.add_argument("--requests", type=int, default=24)
    p_sim.add_argument("--tokens", type=int, default=256)
    p_sim.add_argument("--out", type=Path, required=True)

    p_aud = sub.add_parser("audit", help="Independently audit a benchmark output directory.")
    p_aud.add_argument("results_dir", type=Path)
    p_aud.add_argument("--allow-non-exact", action="store_true")
    p_aud.add_argument("--out", type=Path, default=None)

    p_nsys = sub.add_parser("nsys-analyze", help="Analyze Nsight Systems CSV exports into DFlash bottleneck buckets.")
    p_nsys.add_argument("--kern-csv", type=Path, required=True)
    p_nsys.add_argument("--api-csv", type=Path, default=None)
    p_nsys.add_argument("--wall-ms", type=float, default=None)
    p_nsys.add_argument("--out", type=Path, default=None)

    p_vllm = sub.add_parser("vllm-bench", help="Benchmark a live vLLM / SGLang OpenAI-compatible DFlash server.")
    p_vllm.add_argument("--base-url", default="http://127.0.0.1:8000")
    p_vllm.add_argument("--model", default="Qwen/Qwen3-8B")
    p_vllm.add_argument("--dataset", default="math500")
    p_vllm.add_argument("--max-samples", type=int, default=64)
    p_vllm.add_argument("--concurrency", type=int, default=1)
    p_vllm.add_argument("--max-new-tokens", type=int, default=2048)
    p_vllm.add_argument("--temperature", type=float, default=0.0)
    p_vllm.add_argument("--out", type=Path, required=True)

    p_up = sub.add_parser("upstream-audit", help="Export the Dec 2026 vLLM/SGLang DFlash upstream audit.")
    p_up.add_argument("--out", type=Path, default=None)

    p_chk = sub.add_parser("kernel-check", help="Run Triton/reference kernel numerical parity self-check.")
    p_chk.add_argument("--device", default="cpu")

    args = parser.parse_args(argv)

    if args.cmd == "adaptive-sim":
        rows = run_adaptive_policy_sweep(
            hardware_key=args.hardware,
            num_requests=args.requests,
            tokens_per_request=args.tokens,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2) + "\n")
        print(f"Wrote {len(rows)} simulation rows to {args.out}")

    elif args.cmd == "audit":
        rep = audit_run(args.results_dir, require_greedy_exact=not args.allow_non_exact)
        text = json.dumps(rep, indent=2)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n")
        print(text)

    elif args.cmd == "nsys-analyze":
        rep = analyze_nsys_csv(args.kern_csv, api_csv_text_or_path=args.api_csv, wall_ms=args.wall_ms).to_dict()
        text = json.dumps(rep, indent=2)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n")
        print(text)

    elif args.cmd == "vllm-bench":
        items, _ = load_cohort(args.dataset, max_samples=args.max_samples, offline=False)
        rep = benchmark_openai_server(
            base_url=args.base_url,
            model=args.model,
            items=items,
            concurrency=args.concurrency,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            output_path=args.out,
        )
        print(json.dumps({k: v for k, v in rep.items() if k != "requests"}, indent=2))

    elif args.cmd == "upstream-audit":
        rep = export_audit_summary()
        text = json.dumps(rep, indent=2)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n")
        print(text)

    elif args.cmd == "kernel-check":
        res = self_check_kernels(device=args.device)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
