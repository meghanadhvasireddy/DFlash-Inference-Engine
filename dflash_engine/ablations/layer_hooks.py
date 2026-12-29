"""Ablation 01: Selective 5-layer hidden-state capture via forward hooks.

Upstream `z-lab/dflash/dflash/model.py` passes `output_hidden_states=True` to the
36-layer Qwen3-8B target on every prefill and verification step, keeping all 37
layer tensors alive in Python until `extract_context_feature` slices 5 of them.
`SelectiveLayerCapture` hooks ONLY `target_layer_ids` (e.g., [1, 9, 17, 25, 33])
and writes directly into a reusable contiguous scratch buffer `[1, max_len, 5*H]`
during decode steps.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn


def _resolve_decoder_layers(target: nn.Module) -> nn.ModuleList:
    if hasattr(target, "layers"):
        return target.layers
    if hasattr(target, "model") and hasattr(target.model, "layers"):
        return target.model.layers
    if hasattr(target, "language_model") and hasattr(target.language_model, "model"):
        return target.language_model.model.layers
    raise AttributeError(f"Cannot locate decoder layers on {type(target).__name__}")


class SelectiveLayerCapture:
    """Zero-bloat hook manager capturing only `target_layer_ids`."""

    def __init__(
        self,
        target: nn.Module,
        target_layer_ids: Sequence[int],
        *,
        hidden_size: int | None = None,
        max_block_size: int = 16,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        self.target = target
        self.target_layer_ids = tuple(int(i) for i in target_layer_ids)
        self._slots: list[torch.Tensor | None] = [None] * len(self.target_layer_ids)
        self._handles: list[Any] = []
        self._enabled: bool = True
        self._decode_buf: torch.Tensor | None = None
        if hidden_size is not None and device is not None and dtype is not None:
            self._decode_buf = torch.empty(
                (1, max_block_size, len(self.target_layer_ids) * hidden_size),
                device=device,
                dtype=dtype,
            )

    def __enter__(self) -> "SelectiveLayerCapture":
        layers = _resolve_decoder_layers(self.target)
        for slot_idx, lid in enumerate(self.target_layer_ids):
            def _make_hook(idx: int):
                def _hook(_mod, _inp, out):
                    if not self._enabled:
                        return
                    h = out[0] if isinstance(out, tuple) else out
                    self._slots[idx] = h
                return _hook

            self._handles.append(layers[lid].register_forward_hook(_make_hook(slot_idx)))
        return self

    def __exit__(self, *_exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.clear()

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled

    def clear(self) -> None:
        for i in range(len(self._slots)):
            self._slots[i] = None

    def extract(self, num_tokens: int | None = None) -> torch.Tensor:
        """Assemble `[B, T, K*H]` from captured layers, reusing decode scratch when possible."""
        first = self._slots[0]
        if first is None:
            raise RuntimeError("SelectiveLayerCapture.extract called before a hooked forward pass.")
        bsz, seq_len, hdim = first.shape
        take = seq_len if num_tokens is None else min(num_tokens, seq_len)

        if (
            self._decode_buf is not None
            and bsz == 1
            and take <= self._decode_buf.shape[1]
            and first.device == self._decode_buf.device
            and first.dtype == self._decode_buf.dtype
        ):
            out = self._decode_buf[:, :take, :]
            for idx, tensor in enumerate(self._slots):
                assert tensor is not None
                out[:, :, idx * hdim : (idx + 1) * hdim].copy_(tensor[:, :take, :])
            return out

        return torch.cat([t[:, :take, :] for t in self._slots if t is not None], dim=-1)
