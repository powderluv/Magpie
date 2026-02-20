###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""
Result classes for benchmark mode.

Parses and structures benchmark results from InferenceMAX output.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ThroughputMetrics:
    """Throughput metrics from benchmark."""
    request_throughput: float = 0.0  # requests/second
    output_throughput: float = 0.0  # tokens/second
    total_token_throughput: float = 0.0  # tokens/second (input + output)
    completed_requests: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    duration_seconds: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "request_throughput": self.request_throughput,
            "output_throughput": self.output_throughput,
            "total_token_throughput": self.total_token_throughput,
            "completed_requests": self.completed_requests,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "duration_seconds": self.duration_seconds,
        }


@dataclass
class LatencyMetrics:
    """Latency metrics from benchmark."""
    # Time to First Token (ms)
    ttft_mean: float = 0.0
    ttft_median: float = 0.0
    ttft_p99: float = 0.0
    ttft_std: float = 0.0
    
    # Time per Output Token (ms)
    tpot_mean: float = 0.0
    tpot_median: float = 0.0
    tpot_p99: float = 0.0
    tpot_std: float = 0.0
    
    # Inter-token Latency (ms)
    itl_mean: float = 0.0
    itl_median: float = 0.0
    itl_p99: float = 0.0
    itl_std: float = 0.0
    
    # End-to-end Latency (ms)
    e2el_mean: float = 0.0
    e2el_median: float = 0.0
    e2el_p99: float = 0.0
    e2el_std: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "ttft": {
                "mean_ms": self.ttft_mean,
                "median_ms": self.ttft_median,
                "p99_ms": self.ttft_p99,
                "std_ms": self.ttft_std,
            },
            "tpot": {
                "mean_ms": self.tpot_mean,
                "median_ms": self.tpot_median,
                "p99_ms": self.tpot_p99,
                "std_ms": self.tpot_std,
            },
            "itl": {
                "mean_ms": self.itl_mean,
                "median_ms": self.itl_median,
                "p99_ms": self.itl_p99,
                "std_ms": self.itl_std,
            },
            "e2el": {
                "mean_ms": self.e2el_mean,
                "median_ms": self.e2el_median,
                "p99_ms": self.e2el_p99,
                "std_ms": self.e2el_std,
            },
        }


@dataclass
class KernelMetrics:
    """Kernel-level metrics from profiling."""
    name: str = ""
    time_ms: float = 0.0
    percent: float = 0.0
    calls: int = 0
    category: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        d = {
            "name": self.name,
            "time_ms": self.time_ms,
            "percent": self.percent,
            "calls": self.calls,
        }
        if self.category:
            d["category"] = self.category
        return d
    
    def to_kernel_stat(self) -> Dict[str, Any]:
        """Convert to kernel stats format compatible with gap analysis."""
        return {
            "name": self.name,
            "calls": self.calls,
            "self_cuda_total_us": self.time_ms * 1000.0,
            "avg_time_us": (self.time_ms * 1000.0 / self.calls) if self.calls > 0 else 0.0,
            "total_pct": self.percent,
        }


@dataclass
class BenchmarkResult:
    """
    Complete benchmark result.
    
    Aggregates results from InferenceMAX benchmark execution including
    throughput, latency, and optional profiling data.
    """
    success: bool = False
    framework: str = ""
    model: str = ""
    
    # Metrics
    throughput: Optional[ThroughputMetrics] = None
    latency: Optional[LatencyMetrics] = None
    
    # Kernel profiling (from torch_profiler or system_profiler)
    kernel_summary: List[KernelMetrics] = field(default_factory=list)
    top_bottlenecks: List[str] = field(default_factory=list)
    
    # TraceLens analysis results
    tracelens_analysis: Optional[Dict[str, Any]] = None
    
    # Gap analysis results
    gap_analysis: Optional[Dict[str, Any]] = None
    
    # Execution info
    workspace_dir: str = ""
    execution_time: float = 0.0
    
    # Errors
    errors: List[str] = field(default_factory=list)
    
    # Raw data
    raw_result: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        d = {
            "success": self.success,
            "framework": self.framework,
            "model": self.model,
            "throughput": self.throughput.to_dict() if self.throughput else None,
            "latency": self.latency.to_dict() if self.latency else None,
            "kernel_summary": [k.to_dict() for k in self.kernel_summary],
            "top_bottlenecks": self.top_bottlenecks,
            "tracelens_analysis": self.tracelens_analysis,
            "workspace_dir": self.workspace_dir,
            "execution_time": self.execution_time,
            "errors": self.errors,
        }
        if self.gap_analysis:
            d["gap_analysis"] = self.gap_analysis
        return d
    
    def get_kernel_stats(self) -> List[Dict[str, Any]]:
        """Convert kernel_summary to kernel stats format for gap analysis."""
        return [k.to_kernel_stat() for k in self.kernel_summary]
    
    def get_summary(self) -> str:
        """Generate human-readable summary."""
        lines = [
            f"{'=' * 60}",
            f"Benchmark Result: {self.framework.upper()}",
            f"{'=' * 60}",
            f"Model: {self.model}",
            f"Status: {'SUCCESS' if self.success else 'FAILED'}",
        ]
        
        if self.throughput:
            lines.extend([
                "",
                "Throughput:",
                f"  Request throughput: {self.throughput.request_throughput:.2f} req/s",
                f"  Output throughput: {self.throughput.output_throughput:.2f} tok/s",
                f"  Total throughput: {self.throughput.total_token_throughput:.2f} tok/s",
                f"  Completed requests: {self.throughput.completed_requests}",
                f"  Duration: {self.throughput.duration_seconds:.2f}s",
            ])
        
        if self.latency:
            lines.extend([
                "",
                "Latency:",
                f"  TTFT (mean/p99): {self.latency.ttft_mean:.2f}ms / {self.latency.ttft_p99:.2f}ms",
                f"  TPOT (mean/p99): {self.latency.tpot_mean:.2f}ms / {self.latency.tpot_p99:.2f}ms",
                f"  ITL (mean/p99): {self.latency.itl_mean:.2f}ms / {self.latency.itl_p99:.2f}ms",
                f"  E2EL (mean/p99): {self.latency.e2el_mean:.2f}ms / {self.latency.e2el_p99:.2f}ms",
            ])
        
        if self.top_bottlenecks:
            lines.extend([
                "",
                "Top Bottleneck Kernels:",
            ])
            for i, kernel in enumerate(self.top_bottlenecks[:5], 1):
                lines.append(f"  {i}. {kernel}")
        
        if self.tracelens_analysis:
            lines.extend([
                "",
                "TraceLens Analysis:",
            ])
            if self.tracelens_analysis.get("output_files"):
                lines.append(f"  Output files: {len(self.tracelens_analysis['output_files'])}")
                # Show first few files
                for f in self.tracelens_analysis["output_files"][:3]:
                    lines.append(f"    - {Path(f).name}")
                if len(self.tracelens_analysis["output_files"]) > 3:
                    lines.append(f"    ... and {len(self.tracelens_analysis['output_files']) - 3} more")
            if self.tracelens_analysis.get("errors"):
                for err in self.tracelens_analysis["errors"]:
                    lines.append(f"  Warning: {err}")
        
        if self.errors:
            lines.extend([
                "",
                "Errors:",
            ])
            for err in self.errors:
                lines.append(f"  - {err}")
        
        lines.extend([
            "",
            f"Workspace: {self.workspace_dir}",
            f"Execution time: {self.execution_time:.2f}s",
            f"{'=' * 60}",
        ])
        
        return "\n".join(lines)


class ResultParser:
    """
    Parses InferenceMAX benchmark output into structured results.
    """
    
    @staticmethod
    def parse_inferencemax_result(
        result_file: Path,
        framework: str = "",
        model: str = "",
    ) -> BenchmarkResult:
        """
        Parse InferenceMAX result JSON file.
        
        Args:
            result_file: Path to inferencemax_result.json
            framework: Framework name
            model: Model name
        
        Returns:
            Parsed BenchmarkResult
        """
        result = BenchmarkResult(framework=framework, model=model)
        
        if not result_file.exists():
            result.errors.append(f"Result file not found: {result_file}")
            return result
        
        try:
            with open(result_file, 'r') as f:
                data = json.load(f)
            
            result.raw_result = data
            result.success = True
            
            # Parse throughput metrics
            result.throughput = ThroughputMetrics(
                request_throughput=data.get("request_throughput", 0.0),
                output_throughput=data.get("output_throughput", 0.0),
                total_token_throughput=data.get("total_token_throughput", 0.0),
                completed_requests=data.get("completed", 0),
                total_input_tokens=data.get("total_input_tokens", 0),
                total_output_tokens=data.get("total_output_tokens", 0),
                duration_seconds=data.get("duration", 0.0),
            )
            
            # Parse latency metrics
            result.latency = LatencyMetrics(
                ttft_mean=data.get("mean_ttft_ms", 0.0),
                ttft_median=data.get("median_ttft_ms", 0.0),
                ttft_p99=data.get("p99_ttft_ms", 0.0),
                ttft_std=data.get("std_ttft_ms", 0.0),
                tpot_mean=data.get("mean_tpot_ms", 0.0),
                tpot_median=data.get("median_tpot_ms", 0.0),
                tpot_p99=data.get("p99_tpot_ms", 0.0),
                tpot_std=data.get("std_tpot_ms", 0.0),
                itl_mean=data.get("mean_itl_ms", 0.0),
                itl_median=data.get("median_itl_ms", 0.0),
                itl_p99=data.get("p99_itl_ms", 0.0),
                itl_std=data.get("std_itl_ms", 0.0),
                e2el_mean=data.get("mean_e2el_ms", 0.0),
                e2el_median=data.get("median_e2el_ms", 0.0),
                e2el_p99=data.get("p99_e2el_ms", 0.0),
                e2el_std=data.get("std_e2el_ms", 0.0),
            )
            
            # Extract model info if not provided
            if not result.model and "model_id" in data:
                result.model = data["model_id"]
            
            logger.info(f"Parsed benchmark result: {result.throughput.request_throughput:.2f} req/s")
            
        except json.JSONDecodeError as e:
            result.errors.append(f"Failed to parse JSON: {e}")
        except Exception as e:
            result.errors.append(f"Failed to parse result: {e}")
        
        return result
    
    @staticmethod
    def parse_torch_trace(trace_dir: Path) -> List[KernelMetrics]:
        """
        Parse PyTorch profiler trace for kernel metrics.

        Handles .json, .json.gz, and .pt.trace.json.gz files.
        Merges kernel stats across all ranks/files in the directory.

        Args:
            trace_dir: Directory containing torch trace files

        Returns:
            List of kernel metrics sorted by time descending
        """
        if not trace_dir.exists():
            return []

        try:
            from .trace_processor import process_trace_directory
            stats = process_trace_directory(trace_dir)
        except Exception as e:
            logger.warning(f"trace_processor failed: {e}, falling back to basic parse")
            return []

        kernels = []
        for s in stats:
            time_ms = s.get("self_cuda_total_us", 0) / 1000.0
            kernels.append(KernelMetrics(
                name=s["name"],
                time_ms=time_ms,
                percent=s.get("total_pct", 0),
                calls=s.get("calls", 0),
            ))
        return kernels

