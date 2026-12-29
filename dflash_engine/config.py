"""Pinned model specs, Table 1 benchmark targets, and hardware roofline parameters."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DFlashModelSpec:
    name: str
    target_model_id: str
    draft_model_id: str
    num_target_layers: int
    num_draft_layers: int
    target_layer_ids: tuple[int, ...]
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    block_size: int
    mask_token_id: int
    eos_token_id: int
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 40960

    @property
    def num_kv_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def target_weight_bytes_bf16(self) -> int:
        # Approximate parameter byte footprint in BF16 for analytical roofline calculations.
        attn = (
            self.hidden_size * (self.num_attention_heads * self.head_dim)
            + 2 * self.hidden_size * (self.num_key_value_heads * self.head_dim)
            + (self.num_attention_heads * self.head_dim) * self.hidden_size
        )
        mlp = 3 * self.hidden_size * self.intermediate_size
        layers = self.num_target_layers * (attn + mlp)
        embed_head = 2 * self.vocab_size * self.hidden_size
        return (layers + embed_head) * 2

    @property
    def draft_weight_bytes_bf16(self) -> int:
        attn = (
            self.hidden_size * (self.num_attention_heads * self.head_dim)
            + 2 * self.hidden_size * (self.num_key_value_heads * self.head_dim)
            + (self.num_attention_heads * self.head_dim) * self.hidden_size
        )
        mlp = 3 * self.hidden_size * self.intermediate_size
        fc = len(self.target_layer_ids) * self.hidden_size * self.hidden_size
        # Draft shares embed_tokens and lm_head with target.
        return (self.num_draft_layers * (attn + mlp) + fc) * 2


DFLASH_QWEN3_8B_SPEC = DFlashModelSpec(
    name="qwen3-8b",
    target_model_id="Qwen/Qwen3-8B",
    draft_model_id="z-lab/Qwen3-8B-DFlash-b16",
    num_target_layers=36,
    num_draft_layers=5,
    target_layer_ids=(1, 9, 17, 25, 33),
    hidden_size=4096,
    intermediate_size=12288,
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    vocab_size=151936,
    block_size=16,
    mask_token_id=151669,
    eos_token_id=151645,
)

DFLASH_QWEN3_4B_SPEC = DFlashModelSpec(
    name="qwen3-4b",
    target_model_id="Qwen/Qwen3-4B",
    draft_model_id="z-lab/Qwen3-4B-DFlash-b16",
    num_target_layers=36,
    num_draft_layers=5,
    target_layer_ids=(1, 9, 17, 25, 33),
    hidden_size=2560,
    intermediate_size=9728,
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    vocab_size=151936,
    block_size=16,
    mask_token_id=151669,
    eos_token_id=151645,
)

# Pinned Table 1 greedy decoding speedups and acceptance lengths (arXiv:2602.06036, Qwen3-8B, H200).
TABLE1_QWEN3_8B_TARGETS: dict[str, dict[str, float | str]] = {
    "gsm8k": {"category": "math", "speedup": 5.15, "tau": 6.54},
    "math500": {"category": "math", "speedup": 6.08, "tau": 7.87},
    "aime25": {"category": "math", "speedup": 5.62, "tau": 7.08},
    "humaneval": {"category": "code", "speedup": 5.14, "tau": 6.50},
    "mbpp": {"category": "code", "speedup": 4.65, "tau": 5.95},
    "livecodebench": {"category": "code", "speedup": 5.51, "tau": 7.27},
    "mt-bench": {"category": "chat", "speedup": 2.75, "tau": 4.24},
}


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_expected_benchmarks() -> dict[str, Any]:
    path = repo_root() / "benchmarks" / "expected_table1.json"
    return json.loads(path.read_text())
