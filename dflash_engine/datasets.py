"""Deterministic benchmark prompt loading and SHA-256 cohort provenance hashing.

Covers all 7 tasks in DFlash Table 1 (arXiv:2602.06036):
gsm8k, math500, aime25, humaneval, mbpp, livecodebench, mt-bench,
plus a built-in zero-network deterministic mini-cohort for offline CI & unit testing.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class PromptItem:
    cohort_index: int
    task: str
    item_id: str
    turns: tuple[str, ...]


DATASET_SPECS: dict[str, dict[str, Any]] = {
    "gsm8k": {
        "load_args": ("openai/gsm8k", "main"),
        "load_kwargs": {"split": "test"},
        "format": lambda x: f"{x['question']}\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
        "multi_turn": False,
    },
    "math500": {
        "load_args": ("HuggingFaceH4/MATH-500",),
        "load_kwargs": {"split": "test"},
        "format": lambda x: f"{x['problem']}\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
        "multi_turn": False,
    },
    "aime25": {
        "load_args": ("math-ai/aime25",),
        "load_kwargs": {"split": "test"},
        "format": lambda x: f"{x['problem']}\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
        "multi_turn": False,
    },
    "humaneval": {
        "load_args": ("openai/openai_humaneval",),
        "load_kwargs": {"split": "test"},
        "format": lambda x: f"Write a solution to the following problem and make sure that it passes the tests:\n```python\n{x['prompt']}\n```",
        "multi_turn": False,
    },
    "mbpp": {
        "load_args": ("google-research-datasets/mbpp", "sanitized"),
        "load_kwargs": {"split": "test"},
        "format": lambda x: x["prompt"],
        "multi_turn": False,
    },
    "livecodebench": {
        "load_args": ("livecodebench/code_generation_lite", "release_v5"),
        "load_kwargs": {"split": "test"},
        "format": lambda x: f"Solve the following competitive programming problem in Python:\n{x['question_content']}",
        "multi_turn": False,
    },
    "mt-bench": {
        "load_args": ("HuggingFaceH4/mt_bench_prompts",),
        "load_kwargs": {"split": "train"},
        "format": lambda x: tuple(x["prompt"]),
        "multi_turn": True,
    },
}

# Built-in deterministic smoke cohort spanning Math, Code, and Chat (matches Table 1 taxonomy).
OFFLINE_SMOKE_COHORT: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "gsm8k": [
        (
            "gsm8k_0",
            (
                "A bookstore has 48 math books and twice as many physics books. If 15 math books and 24 physics books are sold, how many books remain?\nPlease reason step by step, and put your final answer within \\boxed{}.",
            ),
        ),
        (
            "gsm8k_1",
            (
                "A train travels at 72 km/h for 2.5 hours and then at 90 km/h for 1.5 hours. What is the total distance traveled in kilometers?\nPlease reason step by step, and put your final answer within \\boxed{}.",
            ),
        ),
        (
            "gsm8k_2",
            (
                "Maya saves $18 every week for 14 weeks, then spends $75 on a backpack. How much money does she have left?\nPlease reason step by step, and put your final answer within \\boxed{}.",
            ),
        ),
        (
            "gsm8k_3",
            (
                "Three printers together print 360 pages in 6 minutes at equal rates. How many pages can 5 such printers print in 10 minutes?\nPlease reason step by step, and put your final answer within \\boxed{}.",
            ),
        ),
    ],
    "math500": [
        (
            "math500_0",
            (
                "How many positive whole-number divisors does 196 have?\nPlease reason step by step, and put your final answer within \\boxed{}.",
            ),
        ),
        (
            "math500_1",
            (
                "Find the sum of all integer values of x such that x^2 - 5x - 14 <= 0.\nPlease reason step by step, and put your final answer within \\boxed{}.",
            ),
        ),
        (
            "math500_2",
            (
                "Compute the remainder when 3^2026 is divided by 7.\nPlease reason step by step, and put your final answer within \\boxed{}.",
            ),
        ),
        (
            "math500_3",
            (
                "If a + b = 10 and ab = 21, what is the value of a^3 + b^3?\nPlease reason step by step, and put your final answer within \\boxed{}.",
            ),
        ),
    ],
    "humaneval": [
        (
            "humaneval_0",
            (
                "Write a solution to the following problem and make sure that it passes the tests:\n```python\ndef longest_increasing_subsequence(nums: list[int]) -> int:\n    \"\"\"Return the length of the strictly longest increasing subsequence in nums.\"\"\"\n```",
            ),
        ),
        (
            "humaneval_1",
            (
                "Write a solution to the following problem and make sure that it passes the tests:\n```python\ndef merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    \"\"\"Merge all overlapping closed intervals and return them sorted by start.\"\"\"\n```",
            ),
        ),
        (
            "humaneval_2",
            (
                "Write a solution to the following problem and make sure that it passes the tests:\n```python\ndef is_balanced_brackets(s: str) -> bool:\n    \"\"\"Return True iff (), [], {} brackets in s are balanced.\"\"\"\n```",
            ),
        ),
        (
            "humaneval_3",
            (
                "Write a solution to the following problem and make sure that it passes the tests:\n```python\ndef run_length_encode(s: str) -> list[tuple[str, int]]:\n    \"\"\"Compress consecutive identical characters into (char, count) tuples.\"\"\"\n```",
            ),
        ),
    ],
    "mt-bench": [
        (
            "mtbench_0",
            (
                "Explain why speculative decoding speeds up autoregressive LLM inference without changing the output distribution, using a concrete analogy.",
            ),
        ),
        (
            "mtbench_1",
            (
                "Compare memory-bandwidth-bound and compute-bound GPU regimes during batched transformer decoding in three concise paragraphs.",
            ),
        ),
        (
            "mtbench_2",
            (
                "Draft a short technical RFC proposing a zero-host-sync adaptive speculation controller for an LLM serving engine.",
            ),
        ),
        (
            "mtbench_3",
            (
                "Summarize the key trade-offs between KV-cache eviction, quantization, and prefix sharing in multi-tenant inference servers.",
            ),
        ),
    ],
}


def compute_cohort_sha256(items: list[PromptItem]) -> str:
    payload = [asdict(item) for item in items]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_cohort(
    task: str,
    max_samples: int | None = None,
    seed: int = 42,
    offline: bool = False,
) -> tuple[list[PromptItem], str]:
    """Load a deterministic prompt cohort and return (items, cohort_sha256).

    Matches z-lab/dflash's random.Random(42).shuffle order when loading from HF datasets.
    """
    if offline:
        pool = OFFLINE_SMOKE_COHORT.get(task)
        if pool is None:
            # Synthesize from math500/humaneval/mt-bench for tasks without inline fixture.
            fallback_key = "math500" if task in {"aime25"} else "humaneval" if task in {"mbpp", "livecodebench"} else "mt-bench"
            pool = OFFLINE_SMOKE_COHORT[fallback_key]
        raw = [(f"{task}_{i}", turns) for i, (_, turns) in enumerate(pool)]
    else:
        if task not in DATASET_SPECS:
            raise ValueError(f"Unknown task '{task}'. Available: {sorted(DATASET_SPECS)}")
        from datasets import load_dataset

        spec = DATASET_SPECS[task]
        ds = load_dataset(*spec["load_args"], **spec["load_kwargs"])
        raw = []
        for idx, row in enumerate(ds):
            formatted = spec["format"](row)
            turns = tuple(formatted) if spec["multi_turn"] else (formatted,)
            item_id = str(row.get("task_id", row.get("question_id", row.get("id", f"{task}_{idx}"))))
            raw.append((item_id, turns))

    order = list(range(len(raw)))
    random.Random(seed).shuffle(order)
    if max_samples is not None:
        order = order[: min(max_samples, len(order))]

    items = [
        PromptItem(
            cohort_index=ci,
            task=task,
            item_id=raw[orig_idx][0],
            turns=raw[orig_idx][1],
        )
        for ci, orig_idx in enumerate(order)
    ]
    return items, compute_cohort_sha256(items)
