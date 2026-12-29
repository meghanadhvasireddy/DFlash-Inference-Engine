"""Zero-overhead NVTX range context manager for Nsight Systems (`nsys`) tracing."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch


@contextmanager
def nvtx_range(name: str, *, enabled: bool = True) -> Iterator[None]:
    """Emit an NVTX marker when CUDA NVTX is available and enabled; no-op otherwise."""
    if enabled and torch.cuda.is_available():
        torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()
    else:
        yield
