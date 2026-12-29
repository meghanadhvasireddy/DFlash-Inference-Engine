"""vLLM serving integration, Dec 2026 upstream PR audit, and non-duplicative patch."""

from .adaptive_scheduler_patch import (
    VLLMDFlashBatchState,
    VLLMDFlashRequestSlot,
    VLLMDFlashStepPlan,
    plan_vllm_dflash_step,
)
from .serving_bench import ServingRequestMetrics, benchmark_openai_server
from .upstream_audit import (
    UPSTREAM_AUDIT_DATE,
    UPSTREAM_PR_REGISTRY,
    export_audit_summary,
    identify_non_duplicative_gaps,
)

__all__ = [
    "ServingRequestMetrics",
    "UPSTREAM_AUDIT_DATE",
    "UPSTREAM_PR_REGISTRY",
    "VLLMDFlashBatchState",
    "VLLMDFlashRequestSlot",
    "VLLMDFlashStepPlan",
    "benchmark_openai_server",
    "export_audit_summary",
    "identify_non_duplicative_gaps",
    "plan_vllm_dflash_step",
]
