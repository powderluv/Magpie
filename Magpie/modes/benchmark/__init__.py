###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""
Benchmark mode for framework-level profiling and gap analysis.

This module provides:
- BenchmarkMode: Main class for running vLLM/SGLang benchmarks
- BenchmarkConfig: Configuration for benchmark runs
- BenchmarkResult: Results from benchmark execution
- GapAnalysisReport: Kernel gap analysis report generation
- ModelRegistry: Model configuration resolution
- KernelCategorizer: Kernel categorization by functional area
"""

from .config import BenchmarkConfig, ProfilerConfig, TorchProfilerConfig, SystemProfilerConfig
from .benchmarker import BenchmarkMode
from .result import BenchmarkResult
from .workspace import WorkspaceManager
from .image_selector import ImageSelector
from .inferencemax import InferenceMAXManager, ensure_inferencemax_available
from .gap_analysis import GapAnalysisReport, compare_gap_analyses
from .model_registry import ModelRegistry
from .categorizer import KernelCategorizer
from .trace_processor import (
    process_trace_directory,
    process_trace_file,
    read_kernel_stats_csv,
    write_kernel_stats_csv,
)

__all__ = [
    "BenchmarkMode",
    "BenchmarkConfig",
    "BenchmarkResult",
    "ProfilerConfig",
    "TorchProfilerConfig",
    "SystemProfilerConfig",
    "WorkspaceManager",
    "ImageSelector",
    "InferenceMAXManager",
    "ensure_inferencemax_available",
    "GapAnalysisReport",
    "compare_gap_analyses",
    "ModelRegistry",
    "KernelCategorizer",
    "process_trace_directory",
    "process_trace_file",
    "read_kernel_stats_csv",
    "write_kernel_stats_csv",
]



