"""Structured multi-stage debug tracer for the Fake News Verification Pipeline."""
import time
from datetime import datetime, timezone
from typing import Any, Dict, List


class DebugTracer:
    def __init__(self, input_mode: str):
        self.start_time = time.perf_counter()
        self.trace: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "input_mode": input_mode.upper(),
            "stages": [],
        }

    def log_stage(self, stage_name: str, details: Dict[str, Any]) -> None:
        elapsed_ms = round((time.perf_counter() - self.start_time) * 1000, 2)
        self.trace["stages"].append({
            "stage": stage_name,
            "elapsed_ms": elapsed_ms,
            **details,
        })

    def finalize(self, verdict: str, confidence: float, final_score: float) -> Dict[str, Any]:
        total_ms = round((time.perf_counter() - self.start_time) * 1000, 2)
        self.trace["summary"] = {
            "final_verdict": verdict,
            "confidence_pct": confidence,
            "weighted_credibility_score": final_score,
            "total_elapsed_ms": total_ms,
        }
        return self.trace
