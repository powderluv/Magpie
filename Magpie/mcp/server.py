#!/usr/bin/env python3
###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""
Magpie MCP Server

Single MCP server that exposes multiple GPU kernel evaluation tools.
Tools are automatically discovered by MCP clients.

Kernel Tools:
  - hardware_spec: Get GPU hardware specifications
  - analyze: Analyze kernel correctness and performance
  - compare: Compare multiple kernels
  - configure_gpu: Configure GPU power/frequency settings
  - discover_kernels: Discover analyzable kernels in a project
  - suggest_optimizations: Get optimization suggestions based on analysis results
  - create_kernel_config: Generate kernel config YAML for CLI use

Benchmark Tools:
  - benchmark: Run vLLM/SGLang framework benchmark in Docker
  - list_benchmark_images: List available Docker images per framework/arch
  - list_benchmark_results: List previous benchmark workspaces and summaries
  - get_benchmark_result: Read detailed results from a specific benchmark run
  - compare_benchmark_reports: Compare TraceLens reports across benchmark runs

Gap Analysis Tools:
  - gap_analysis: Categorize kernels and generate gap analysis report (markdown/JSON/CSV)
  - resolve_model_config: Resolve model name to full benchmark configuration
  - list_registered_models: List all models in the registry

Usage:
    python -m Magpie.mcp
"""

import json
import logging
import os
import yaml  # type: ignore[import-untyped]
from pathlib import Path
from typing import List, Dict, Any, TYPE_CHECKING, Optional, Tuple

from mcp.server.fastmcp import FastMCP

# Initialize MCP server
mcp = FastMCP("magpie")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from ..core import SchedulerConfig


def _load_framework_config() -> Dict[str, Any]:
    """
    Load framework configuration from config.yaml.

    Searches for config.yaml in:
    1. Current directory
    2. Magpie package directory

    Returns:
        Configuration dictionary
    """
    # Try current directory first
    config_paths = [
        Path.cwd() / "config.yaml",
        Path.cwd() / "Magpie" / "config.yaml",
        Path(__file__).parent.parent / "config.yaml",  # Magpie/config.yaml
    ]

    for config_path in config_paths:
        if config_path.exists():
            try:
                with open(config_path) as f:
                    return yaml.safe_load(f) or {}
            except Exception as e:
                logger.warning(f"Failed to load config from {config_path}: {e}")

    return {}


def _get_scheduler_config_from_yaml(environment: str = "local") -> "SchedulerConfig":
    """
    Get scheduler configuration from framework config.yaml.

    Args:
        environment: Execution environment override

    Returns:
        SchedulerConfig with settings from config.yaml
    """
    from ..core import SchedulerConfig, EnvironmentType

    config = _load_framework_config()
    sched_cfg = config.get("scheduler", {})

    # Get settings from config, with defaults
    max_workers = sched_cfg.get("max_workers", 1)
    docker_image = sched_cfg.get("docker_image", None)

    # Environment can be overridden by parameter
    env_type = EnvironmentType(environment.lower())

    return SchedulerConfig(
        environment_type=env_type,
        max_workers=max_workers,
        docker_image=docker_image,
    )


# =============================================================================
# Tool 1: hardware_spec
# =============================================================================
@mcp.tool()
def hardware_spec(
    device_id: int = 0,
    include_all: bool = False,
) -> str:
    """
    Get GPU hardware specifications.

    Args:
        device_id: GPU device ID to query (default: 0)
        include_all: If True, returns info for all available GPUs

    Returns:
        JSON with GPU info: vendor, architecture, power, clocks, temperature, memory
    """
    from ..utils import GPUController, MultiGPUController, get_gpu_count

    try:
        if include_all:
            multi_controller = MultiGPUController()
            all_info = multi_controller.get_all_hardware_info()
            result = {
                "gpu_count": len(all_info),
                "gpus": {str(d): info.to_dict() for d, info in all_info.items()},
            }
        else:
            controller = GPUController(device_id=device_id)
            info = controller.get_hardware_info()
            result = {"gpu_count": get_gpu_count(), "gpu": info.to_dict()}
        return json.dumps(result, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


# =============================================================================
# Tool 2: analyze
# =============================================================================
@mcp.tool()
def analyze(
    kernel_path: str,
    testcase_command: str,
    kernel_type: str = "hip",
    working_dir: str = "",
    compile_command: str = "",
    check_performance: bool = True,
    environment: str = "local",
) -> str:
    """
    Analyze a GPU kernel for correctness and performance.

    Args:
        kernel_path: Path to kernel source file (.hip, .cu, .py)
        testcase_command: Command to run the test case
        kernel_type: "hip", "cuda", or "pytorch"
        working_dir: Working directory (default: kernel's parent dir)
        compile_command: Custom compile command (optional)
        check_performance: Run performance profiling (default: True)
        environment: Execution environment "local" or "container"

    Returns:
        JSON with comprehensive analysis results including:
        - compiling_state, correctness_state, performance_state
        - score (0.0 - 1.0)
        - compiling_result: compilation details (if applicable)
        - correctness_result: testcase execution results
        - performance_result: detailed performance metrics
          - summary: key GPU metrics (VALU_FLOPs, MFMA_FLOPs, utilization, etc.)
          - kernels: per-kernel statistics (dispatch count, duration)
          - workload_dir: path to raw profiler data
    """
    from ..config import KernelType, KernelEvalConfig
    from ..core import Scheduler

    try:
        # Parse kernel type
        type_map = {
            "hip": KernelType.HIP,
            "cuda": KernelType.CUDA,
            "pytorch": KernelType.PYTORCH,
            "torch": KernelType.PYTORCH,
        }
        ktype = type_map.get(kernel_type.lower(), KernelType.HIP)

        kernel_file = Path(kernel_path)
        kernel_config = KernelEvalConfig(
            kernel_id=kernel_file.stem,
            kernel_type=ktype,
            source_file_path=[str(kernel_file)],
            testcase_command=testcase_command.split(),
            compiling_command=compile_command.split() if compile_command else None,
            working_dir=working_dir or str(kernel_file.parent),
        )

        # Create scheduler with config from config.yaml
        scheduler_config = _get_scheduler_config_from_yaml(environment)
        scheduler = Scheduler(scheduler_config)

        if not scheduler.initialize():
            return json.dumps({"error": "Failed to initialize scheduler"})

        # Build kernel_config dict for output
        kernel_config_dict = {
            "kernel_id": kernel_config.kernel_id,
            "kernel_type": ktype.name,
            "source_file_path": kernel_config.source_file_path,
            "testcase_command": testcase_command,
            "working_dir": kernel_config.working_dir,
        }
        if compile_command:
            kernel_config_dict["compile_command"] = compile_command

        try:
            # Run analysis via scheduler
            task_result = scheduler.run_analyze(
                kernel_configs=[kernel_config],
                check_performance=check_performance,
            )

            if task_result.success and task_result.results:
                result = task_result.results[0]
                formatted = _format_analysis_result(result, kernel_config, ktype)
                # Add kernel config to output
                formatted["kernel_config"] = kernel_config_dict
                return json.dumps(formatted, indent=2)
            else:
                return json.dumps(
                    {
                        "error": "Analysis failed",
                        "errors": task_result.errors,
                        "kernel_config": kernel_config_dict,
                    }
                )
        finally:
            scheduler.shutdown()

    except Exception as e:
        return json.dumps({
            "error": str(e),
            "kernel_path": kernel_path,
            "kernel_config": {
                "kernel_path": kernel_path,
                "kernel_type": kernel_type,
                "testcase_command": testcase_command,
                "working_dir": working_dir or str(Path(kernel_path).parent),
                "compile_command": compile_command or None,
            }
        })


def _format_analysis_result(result: dict, kernel_config, ktype) -> dict:
    """
    Format analysis result into a comprehensive response.

    Args:
        result: Raw result from analyzer (dict or object)
        kernel_config: Kernel configuration
        ktype: Kernel type enum

    Returns:
        Formatted result dictionary
    """
    if isinstance(result, dict):
        # Result is already a dict
        formatted = {
            "kernel_id": kernel_config.kernel_id,
            "kernel_type": ktype.name,
            "compiling_state": result.get("compiling_state", "UNKNOWN"),
            "correctness_state": result.get("correctness_state", "UNKNOWN"),
            "performance_state": result.get("performance_state", "UNKNOWN"),
            "score": result.get("score", 0.0),
            "errors": result.get("errors", []),
        }

        # Add compiling result if available
        compiling_result = result.get("compiling_result")
        if compiling_result:
            formatted["compiling_result"] = _format_compiling_result(compiling_result)

        # Add correctness result if available
        correctness_result = result.get("correctness_result")
        if correctness_result:
            formatted["correctness_result"] = _format_correctness_result(
                correctness_result
            )

        # Add performance result if available
        performance_result = result.get("performance_result")
        if performance_result:
            formatted["performance_result"] = _format_performance_result(
                performance_result
            )

        return formatted
    else:
        # Result is an object (EvaluationState)
        formatted = {
            "kernel_id": kernel_config.kernel_id,
            "kernel_type": ktype.name,
            "compiling_state": result.compiling_state.name
            if hasattr(result.compiling_state, "name")
            else str(result.compiling_state),
            "correctness_state": result.correctness_state.name
            if hasattr(result.correctness_state, "name")
            else str(result.correctness_state),
            "performance_state": result.performance_state.name
            if hasattr(result.performance_state, "name")
            else str(result.performance_state),
            "score": result.score,
            "errors": result.errors or [],
        }

        if hasattr(result, "compiling_result") and result.compiling_result:
            formatted["compiling_result"] = _format_compiling_result(
                result.compiling_result
            )

        if hasattr(result, "correctness_result") and result.correctness_result:
            formatted["correctness_result"] = _format_correctness_result(
                result.correctness_result
            )

        if hasattr(result, "performance_result") and result.performance_result:
            formatted["performance_result"] = _format_performance_result(
                result.performance_result
            )

        return formatted


def _format_compiling_result(result) -> dict:
    """Format compiling result."""
    if isinstance(result, dict):
        return {
            "success": result.get("success", False),
            "compile_time_seconds": result.get("compile_time_seconds"),
            "errors": result.get("errors"),
        }
    elif hasattr(result, "to_dict"):
        return result.to_dict()
    else:
        return {
            "success": getattr(result, "success", False),
            "compile_time_seconds": getattr(result, "compile_time_seconds", None),
            "errors": getattr(result, "errors", None),
        }


def _format_correctness_result(result) -> dict:
    """Format correctness result."""
    if isinstance(result, dict):
        return {
            "success": result.get("success", False),
            "errors": result.get("errors"),
        }
    elif hasattr(result, "to_dict"):
        return result.to_dict()
    else:
        return {
            "success": getattr(result, "success", False),
            "errors": getattr(result, "errors", None),
        }


def _format_performance_result(result) -> dict:
    """
    Format performance result with summary metrics and kernel statistics.

    Returns a structured dict with:
    - success: bool
    - errors: str or None
    - workload_dir: path to raw profiler data
    - summary: key performance metrics (dict of metric_name -> {value, unit, peak, pct_of_peak})
    - kernels: list of kernel summaries (kernel_name, dispatch_count, duration_ns stats)
    """
    if isinstance(result, dict):
        return {
            "success": result.get("success", False),
            "errors": result.get("errors"),
            "workload_dir": result.get("workload_dir"),
            "summary": result.get("summary", {}),
            "kernels": result.get("kernels", []),
        }
    elif hasattr(result, "to_dict"):
        return result.to_dict()
    else:
        # Handle PerformanceResult object directly
        formatted = {
            "success": getattr(result, "success", False),
            "errors": getattr(result, "errors", None),
            "workload_dir": getattr(result, "workload_dir", None),
        }

        # Extract summary metrics
        if hasattr(result, "get_summary_metrics"):
            formatted["summary"] = result.get_summary_metrics()
        elif hasattr(result, "metrics"):
            summary = {}
            for m in result.metrics:
                summary[m.name] = {
                    "value": m.value,
                    "unit": m.unit,
                }
                if hasattr(m, "peak") and m.peak is not None:
                    summary[m.name]["peak"] = m.peak
                if hasattr(m, "pct_of_peak") and m.pct_of_peak is not None:
                    summary[m.name]["pct_of_peak"] = m.pct_of_peak
            formatted["summary"] = summary
        else:
            formatted["summary"] = {}

        # Extract kernel statistics
        if hasattr(result, "get_kernel_summary"):
            formatted["kernels"] = result.get_kernel_summary()
        else:
            formatted["kernels"] = []

        return formatted


# =============================================================================
# Tool 3: compare
# =============================================================================
@mcp.tool()
def compare(
    kernel_paths: List[str],
    testcase_commands: List[str],
    kernel_type: str = "hip",
    baseline_index: int = 0,
    check_performance: bool = True,
    environment: str = "local",
) -> str:
    """
    Compare multiple GPU kernels for performance and correctness.

    IMPORTANT: testcase_commands is REQUIRED and must have the same length as kernel_paths.
    Each kernel needs its own test command to run.

    Args:
        kernel_paths: List of kernel source file paths (minimum 2)
        testcase_commands: List of test commands for each kernel (REQUIRED, must match kernel_paths length)
        kernel_type: "hip", "cuda", or "pytorch"
        baseline_index: Index of baseline kernel for comparison (default: 0)
        check_performance: Run performance profiling (default: True)
        environment: Execution environment "local" or "container"

    Returns:
        JSON with comparison results, ranking, and summary

    Example:
        compare(
            kernel_paths=["/path/kernel_v1.hip", "/path/kernel_v2.hip"],
            testcase_commands=["./test_v1", "./test_v2"],
            baseline_index=0
        )
    """
    from ..config import KernelType, KernelEvalConfig
    from ..core import Scheduler

    try:
        if len(kernel_paths) < 2:
            return json.dumps({"error": "Compare requires at least 2 kernels"})

        if len(kernel_paths) != len(testcase_commands):
            return json.dumps({
                "error": f"kernel_paths ({len(kernel_paths)}) and testcase_commands ({len(testcase_commands)}) must have the same length"
            })

        type_map = {
            "hip": KernelType.HIP,
            "cuda": KernelType.CUDA,
            "pytorch": KernelType.PYTORCH,
        }
        ktype = type_map.get(kernel_type.lower(), KernelType.HIP)

        kernel_configs = []
        kernel_configs_dict = []  # For output
        for i, (path, cmd) in enumerate(zip(kernel_paths, testcase_commands)):
            kernel_file = Path(path)
            kernel_id = f"kernel_{i}_{kernel_file.stem}"
            kernel_configs.append(
                KernelEvalConfig(
                    kernel_id=kernel_id,
                    kernel_type=ktype,
                    source_file_path=[str(kernel_file)],
                    testcase_command=cmd.split() if cmd else None,
                    working_dir=str(kernel_file.parent),
                )
            )
            # Build config dict for output
            kernel_configs_dict.append({
                "kernel_id": kernel_id,
                "kernel_type": ktype.name,
                "source_file_path": str(kernel_file),
                "testcase_command": cmd or None,
                "working_dir": str(kernel_file.parent),
                "is_baseline": i == baseline_index,
            })

        # Create scheduler with config from config.yaml
        scheduler_config = _get_scheduler_config_from_yaml(environment)
        scheduler = Scheduler(scheduler_config)

        if not scheduler.initialize():
            return json.dumps({
                "error": "Failed to initialize scheduler",
                "kernel_configs": kernel_configs_dict,
            })

        try:
            # Run comparison via scheduler
            task_result = scheduler.run_compare(
                kernel_configs=kernel_configs,
                baseline_index=baseline_index,
                check_performance=check_performance,
            )

            if task_result.success and task_result.results:
                comparison = task_result.results
                if isinstance(comparison, dict):
                    comparison["kernel_configs"] = kernel_configs_dict
                    return json.dumps(comparison, indent=2)
                elif hasattr(comparison, "to_dict"):
                    result_dict = comparison.to_dict()
                    result_dict["kernel_configs"] = kernel_configs_dict
                    return json.dumps(result_dict, indent=2)
                else:
                    return json.dumps({
                        "result": str(comparison),
                        "kernel_configs": kernel_configs_dict,
                    }, indent=2)
            else:
                return json.dumps(
                    {
                        "error": "Comparison failed",
                        "errors": task_result.errors,
                        "kernel_configs": kernel_configs_dict,
                    }
                )
        finally:
            scheduler.shutdown()

    except Exception as e:
        return json.dumps({
            "error": str(e),
            "kernel_paths": kernel_paths,
            "kernel_configs": [
                {
                    "kernel_path": p,
                    "kernel_type": kernel_type,
                    "testcase_command": testcase_commands[i] if i < len(testcase_commands) else None,
                    "is_baseline": i == baseline_index,
                }
                for i, p in enumerate(kernel_paths)
            ],
        })


# =============================================================================
# Tool 4: configure_gpu
# =============================================================================
@mcp.tool()
def configure_gpu(
    device_ids: Optional[List[int]] = None,
    power_limit_watts: Optional[int] = None,
    gpu_clock_mhz: Optional[List[int]] = None,
    mem_clock_mhz: Optional[List[int]] = None,
    reset: bool = False,
) -> str:
    """
    Configure GPU hardware settings. Requires root/sudo permissions.

    Args:
        device_ids: GPU device IDs to configure (default: all GPUs)
        power_limit_watts: Power limit in watts (e.g., 300)
        gpu_clock_mhz: GPU clock range [min, max] MHz (e.g., [1500, 1800])
        mem_clock_mhz: Memory clock range [min, max] MHz
        reset: Reset GPUs to default settings

    Returns:
        JSON with configuration results for each GPU
    """
    from ..utils import MultiGPUController, MultiGPUConfig, GPUConfig

    try:
        controller = MultiGPUController(device_ids=device_ids)

        if reset:
            results = controller.reset_all()
            return json.dumps(
                {
                    "action": "reset",
                    "results": {str(k): v for k, v in results.items()},
                },
                indent=2,
            )

        gpu_clock_tuple: Optional[Tuple[int, int]] = None
        if gpu_clock_mhz:
            if len(gpu_clock_mhz) != 2:
                raise ValueError("gpu_clock_mhz must be [min, max]")
            gpu_clock_tuple = (gpu_clock_mhz[0], gpu_clock_mhz[1])

        mem_clock_tuple: Optional[Tuple[int, int]] = None
        if mem_clock_mhz:
            if len(mem_clock_mhz) != 2:
                raise ValueError("mem_clock_mhz must be [min, max]")
            mem_clock_tuple = (mem_clock_mhz[0], mem_clock_mhz[1])

        default_config = GPUConfig(
            power_limit_watts=power_limit_watts,
            gpu_clock_mhz=gpu_clock_tuple,
            mem_clock_mhz=mem_clock_tuple,
        )

        multi_config = MultiGPUConfig(
            default_config=default_config,
            device_ids=device_ids,
            parallel=True,
        )

        results = controller.apply_config(multi_config)
        return json.dumps(
            {
                "action": "configure",
                "config": {
                    "power_limit_watts": power_limit_watts,
                    "gpu_clock_mhz": gpu_clock_mhz,
                    "mem_clock_mhz": mem_clock_mhz,
                },
                "results": {str(k): v for k, v in results.items()},
            },
            indent=2,
        )
    except Exception as e:
        return json.dumps({"error": str(e)})


# =============================================================================
# Tool 5: discover_kernels
# =============================================================================

# Directories to skip during kernel discovery (for performance)
_SKIP_DIRS = frozenset({
    ".git", ".svn", ".hg",
    "node_modules", "__pycache__", ".cache",
    "venv", ".venv", "env", ".env",
    ".tox", ".nox", ".pytest_cache",
    "third_party", "external", "deps", "vendor",
})


@mcp.tool()
def discover_kernels(
    project_path: str,
    kernel_type: str = "hip",
    include_tests: bool = True,
    include_examples: bool = True,
) -> str:
    """
    Discover analyzable GPU kernels in a project directory.

    Scans the project for kernel source files and attempts to find
    corresponding test binaries or executables.

    Args:
        project_path: Root path of the project to scan
        kernel_type: Type of kernels to find: "hip", "cuda", or "all"
        include_tests: Include test directories in search
        include_examples: Include example directories in search

    Returns:
        JSON with list of discovered kernels, each containing:
        - source_file: Path to kernel source
        - possible_binaries: List of potential test/example binaries
        - suggested_config: Suggested kernel configuration for analyze()
    """
    try:
        project = Path(project_path)
        if not project.exists():
            return json.dumps({"error": f"Project path does not exist: {project_path}"})

        # Define file extensions based on kernel type
        extensions: set[str] = set()
        if kernel_type in ("hip", "all"):
            extensions.update({".hip", ".cpp"})
        if kernel_type in ("cuda", "all"):
            extensions.update({".cu", ".cuh"})

        # Find source files using os.walk (faster, can skip directories)
        discovered = []
        build_dirs = ["build", "bin", "out", "cmake-build-release", "cmake-build-debug"]
        max_results = 50

        for root, dirs, files in os.walk(project):
            # Prune directories we don't want to traverse (modifies dirs in-place)
            dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".")]

            for filename in files:
                # Check extension
                ext = os.path.splitext(filename)[1]
                if ext not in extensions:
                    continue

                source_file = Path(root) / filename
                rel_path = str(source_file.relative_to(project))
                rel_path_lower = rel_path.lower()

                is_test = "test" in rel_path_lower
                is_example = "example" in rel_path_lower

                if not include_tests and is_test:
                    continue
                if not include_examples and is_example:
                    continue

                stem = source_file.stem

                # Generate suggested config (defer binary search for performance)
                suggested_config = {
                    "kernel_path": str(source_file),
                    "kernel_type": "hip" if ext in (".hip", ".cpp") else "cuda",
                    "working_dir": str(project / "build")
                    if (project / "build").exists()
                    else str(project),
                }

                discovered.append(
                    {
                        "source_file": str(source_file),
                        "name": stem,
                        "is_test": is_test,
                        "is_example": is_example,
                        "possible_binaries": [],  # Populated below for top results
                        "suggested_config": suggested_config,
                    }
                )

                # Early exit if we have enough candidates
                if len(discovered) >= max_results * 2:
                    break

            if len(discovered) >= max_results * 2:
                break

        # Sort by relevance (tests first, then examples)
        discovered.sort(
            key=lambda x: (not x["is_test"], not x["is_example"], x["name"])
        )

        # Only search binaries for top results (expensive operation)
        for entry in discovered[:max_results]:
            stem = entry["name"]
            possible_binaries = []

            for build_dir in build_dirs:
                build_path = project / build_dir
                if not build_path.exists():
                    continue

                # Quick scan of build directory for matching binaries
                for binary in build_path.rglob(stem):
                    if binary.is_file() and os.access(binary, os.X_OK):
                        possible_binaries.append(str(binary))
                        if len(possible_binaries) >= 3:
                            break
                if possible_binaries:
                    break

            entry["possible_binaries"] = possible_binaries[:5]
            if possible_binaries:
                entry["suggested_config"]["testcase_command"] = possible_binaries[0]

        return json.dumps(
            {
                "project_path": str(project),
                "kernel_type": kernel_type,
                "total_found": len(discovered),
                "kernels": discovered[:max_results],
            },
            indent=2,
        )

    except Exception as e:
        return json.dumps({"error": str(e)})


# =============================================================================
# Tool 6: suggest_optimizations
# =============================================================================
@mcp.tool()
def suggest_optimizations(
    analysis_result: str,
) -> str:
    """
    Analyze performance results and suggest optimizations.

    Takes the JSON output from analyze() and provides actionable
    optimization suggestions based on the performance metrics.

    Args:
        analysis_result: JSON string from analyze() output

    Returns:
        JSON with optimization suggestions including:
        - bottlenecks: Identified performance bottlenecks
        - suggestions: Specific optimization recommendations
        - priority: Ranked list of optimizations by potential impact
    """
    try:
        data = json.loads(analysis_result)

        suggestions = []
        bottlenecks = []

        # Check if analysis was successful
        if data.get("performance_state") != "SUCCESS":
            return json.dumps(
                {
                    "error": "Performance analysis not available",
                    "reason": data.get("errors", ["Unknown error"]),
                }
            )

        perf = data.get("performance_result", {})
        summary = perf.get("summary", {})
        kernels = perf.get("kernels", [])

        # Analyze CU utilization
        active_cus = summary.get("Active CUs", {})
        if active_cus:
            cu_pct = active_cus.get("pct_of_peak", 0)
            if cu_pct < 50:
                bottlenecks.append(
                    {
                        "type": "low_cu_occupancy",
                        "severity": "high" if cu_pct < 25 else "medium",
                        "value": f"{cu_pct}% CU utilization",
                        "description": "Low Compute Unit occupancy indicates underutilization of GPU resources",
                    }
                )
                suggestions.append(
                    {
                        "category": "parallelism",
                        "suggestion": "Increase thread block size or launch more thread blocks",
                        "impact": "high",
                        "details": f"Current CU utilization is only {cu_pct}%. Consider increasing occupancy by adjusting block dimensions or using more registers efficiently.",
                    }
                )

        # Analyze MFMA utilization
        mfma_util = summary.get("MFMA_Util", {})
        if mfma_util:
            mfma_pct = mfma_util.get("value", 0)
            if mfma_pct < 50:
                # Check if this is a matrix-heavy workload
                mfma_f16 = summary.get("MFMA_FLOPs_F16", {}).get("value", 0)
                mfma_bf16 = summary.get("MFMA_FLOPs_BF16", {}).get("value", 0)
                if mfma_f16 > 0 or mfma_bf16 > 0:
                    bottlenecks.append(
                        {
                            "type": "low_mfma_utilization",
                            "severity": "medium",
                            "value": f"{mfma_pct}% MFMA utilization",
                            "description": "Matrix operations not fully utilizing MFMA units",
                        }
                    )
                    suggestions.append(
                        {
                            "category": "matrix_ops",
                            "suggestion": "Optimize matrix tile sizes for MFMA instructions",
                            "impact": "high",
                            "details": "Consider using tile sizes that match MFMA instruction requirements (16x16, 32x32, etc.)",
                        }
                    )

        # Analyze VALU utilization
        valu_util = summary.get("VALU_Util", {})
        if valu_util:
            valu_pct = valu_util.get("value", 0)
            if valu_pct > 50:
                # High VALU but potentially low MFMA could indicate scalar bottleneck
                mfma_pct = mfma_util.get("value", 0) if mfma_util else 0
                if mfma_pct < 10:
                    suggestions.append(
                        {
                            "category": "vectorization",
                            "suggestion": "Replace scalar operations with matrix operations where possible",
                            "impact": "medium",
                            "details": f"High VALU utilization ({valu_pct}%) with low MFMA ({mfma_pct}%) suggests potential for matrix optimization",
                        }
                    )

        # Analyze memory bandwidth
        vmem_util = summary.get("VMEM_Util", {})
        if vmem_util:
            vmem_pct = vmem_util.get("value", 0)
            if vmem_pct > 70:
                bottlenecks.append(
                    {
                        "type": "memory_bound",
                        "severity": "high",
                        "value": f"{vmem_pct}% VMEM utilization",
                        "description": "Kernel is memory bandwidth limited",
                    }
                )
                suggestions.append(
                    {
                        "category": "memory",
                        "suggestion": "Optimize memory access patterns and use LDS caching",
                        "impact": "high",
                        "details": "Consider coalescing memory accesses, using shared memory (LDS), or reducing memory traffic through computation reuse",
                    }
                )

        # Analyze kernel dispatch overhead
        if kernels:
            short_kernels = [
                k for k in kernels if k.get("duration_ns", {}).get("avg", 0) < 10000
            ]  # < 10µs
            if len(short_kernels) > len(kernels) * 0.5:
                bottlenecks.append(
                    {
                        "type": "kernel_launch_overhead",
                        "severity": "medium",
                        "value": f"{len(short_kernels)} short kernels (<10µs)",
                        "description": "Many short kernel launches can be dominated by launch overhead",
                    }
                )
                suggestions.append(
                    {
                        "category": "fusion",
                        "suggestion": "Fuse multiple short kernels into larger kernels",
                        "impact": "medium",
                        "details": "Consider kernel fusion to reduce launch overhead and improve data locality",
                    }
                )

        # Prioritize suggestions
        priority_order = {"high": 0, "medium": 1, "low": 2}
        suggestions.sort(key=lambda x: priority_order.get(x.get("impact", "low"), 2))

        return json.dumps(
            {
                "kernel_id": data.get("kernel_id", "unknown"),
                "overall_score": data.get("score", 0),
                "bottlenecks": bottlenecks,
                "suggestions": suggestions,
                "summary": {
                    "total_bottlenecks": len(bottlenecks),
                    "total_suggestions": len(suggestions),
                    "high_impact_suggestions": len(
                        [s for s in suggestions if s.get("impact") == "high"]
                    ),
                },
            },
            indent=2,
        )

    except json.JSONDecodeError:
        return json.dumps({"error": "Invalid JSON input"})
    except Exception as e:
        return json.dumps({"error": str(e)})


# =============================================================================
# Tool 7: create_kernel_config
# =============================================================================
@mcp.tool()
def create_kernel_config(
    kernel_id: str,
    kernel_path: str,
    testcase_command: str,
    kernel_type: str = "hip",
    working_dir: str = "",
    compile_command: str = "",
    output_path: str = "",
) -> str:
    """
    Create a kernel configuration YAML content for use with Magpie CLI.

    This tool generates a properly formatted kernel configuration that
    can be used with 'Magpie analyze --kernel-config <file>'.

    NOTE: This tool is READ-ONLY and does not write files to disk.
    The agent should use the returned config_content directly with
    the analyze() tool, or save it manually if needed.

    Args:
        kernel_id: Unique identifier for the kernel
        kernel_path: Path to the kernel source file
        testcase_command: Command to run the test case
        kernel_type: "hip", "cuda", or "pytorch"
        working_dir: Working directory for execution
        compile_command: Custom compile command (optional)
        output_path: DEPRECATED - file saving is disabled for safety

    Returns:
        JSON with:
        - config_content: The YAML configuration content
        - usage: Example command to use the config
    """
    try:
        import yaml

        # Build kernel config
        kernel_config = {
            "kernel": {
                "id": kernel_id,
                "type": kernel_type,
                "source_files": [kernel_path],
                "testcase_command": testcase_command,
            }
        }

        if working_dir:
            kernel_config["kernel"]["working_dir"] = working_dir

        if compile_command:
            kernel_config["kernel"]["compile_command"] = compile_command

        # Generate YAML content
        yaml_content = f"# Kernel Configuration for {kernel_id}\n"
        yaml_content += "# Generated by Magpie MCP\n\n"
        yaml_content += yaml.dump(
            kernel_config, default_flow_style=False, sort_keys=False
        )

        result = {
            "config_content": yaml_content,
            "usage": "python -m Magpie analyze --kernel-config <config_file>",
        }

        # Note: File saving is disabled by default to avoid unintended side effects.
        # The agent should use the config_content directly or save it manually.
        # To enable file saving, uncomment the code below:
        #
        # if output_path:
        #     output_file = Path(output_path)
        #     if output_file.exists():
        #         result["warning"] = f"File {output_path} already exists, not overwriting"
        #     else:
        #         output_file.parent.mkdir(parents=True, exist_ok=True)
        #         output_file.write_text(yaml_content)
        #         result["saved_to"] = str(output_file)
        #         result["usage"] = f"python -m Magpie analyze --kernel-config {output_path}"

        return json.dumps(result, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e)})


# =============================================================================
# Tool 8: benchmark
# =============================================================================
@mcp.tool()
async def benchmark(
    framework: str,
    model: str,
    precision: str = "fp8",
    tp: int = 1,
    concurrency: int = 32,
    input_len: int = 1024,
    output_len: int = 512,
    torch_profiler: bool = True,
    tracelens: bool = False,
    tracelens_export_format: str = "csv",
    docker_image: Optional[str] = None,
    gpu_arch: Optional[str] = None,
    inferencemax_path: str = "",
    hf_cache_path: Optional[str] = None,
    benchmark_script: Optional[str] = None,
    runner_type: Optional[str] = None,
    timeout_seconds: float = 3600.0,
    output_dir: str = "./results",
    extra_envs: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Run a framework-level LLM inference benchmark (vLLM or SGLang).

    Launches the inference server inside a Docker container using InferenceMAX
    scripts, runs a benchmark client, and collects throughput/latency metrics.
    Optionally collects torch profiler traces and runs TraceLens analysis.

    InferenceMAX is auto-cloned if not present.

    Args:
        framework: "vllm" or "sglang"
        model: HuggingFace model name (e.g., "deepseek-ai/DeepSeek-R1-0528")
        precision: Model precision - "fp8", "fp16", "bf16", or "fp4" (default: "fp8")
        tp: Tensor parallelism / number of GPUs (default: 1)
        concurrency: Request concurrency (default: 32)
        input_len: Input sequence length (default: 1024)
        output_len: Output sequence length (default: 512)
        torch_profiler: Enable PyTorch profiler traces (default: True)
        tracelens: Enable TraceLens trace analysis on host after benchmark (default: False)
        tracelens_export_format: TraceLens export format - "csv" or "excel" (default: "csv")
        docker_image: Override automatic Docker image selection (optional)
        gpu_arch: Force GPU architecture, e.g. "gfx942" (auto-detected if omitted)
        inferencemax_path: Path to InferenceMAX installation (auto-cloned if empty)
        hf_cache_path: HuggingFace cache directory (default: ~/.cache/huggingface)
        benchmark_script: Override benchmark script name (e.g., "dsr1_fp8_mi300x.sh")
        runner_type: Hardware runner type (e.g., "mi300x", "h100") - auto-detected if omitted
        timeout_seconds: Benchmark timeout in seconds (default: 3600)
        output_dir: Base directory for results (default: "./results")
        extra_envs: Additional environment variables passed to the Docker container

    Returns:
        JSON with benchmark results including:
        - success: bool
        - framework, model: identifiers
        - throughput: request_throughput (req/s), output_throughput (tok/s), etc.
        - latency: TTFT, TPOT, ITL, E2EL (mean/median/p99/std in ms)
        - kernel_summary: top GPU kernels by time
        - top_bottlenecks: names of top 10 bottleneck kernels
        - tracelens_analysis: TraceLens output files (if enabled)
        - gap_analysis: kernel categorization and bottleneck report (if torch_profiler enabled)
        - workspace_dir: path to all output files
        - execution_time: total wall time in seconds
        - errors: list of error messages (if any)
    """
    from ..modes.benchmark import BenchmarkMode, BenchmarkConfig

    try:
        envs: Dict[str, Any] = {
            "TP": tp,
            "CONC": concurrency,
            "ISL": input_len,
            "OSL": output_len,
            "RANDOM_RANGE_RATIO": 0.5,
        }
        if extra_envs:
            envs.update(extra_envs)

        profiler_cfg = {
            "torch_profiler": {"enabled": torch_profiler},
            "system_profiler": {"enabled": False},
            "tracelens": {
                "enabled": tracelens,
                "export_format": tracelens_export_format,
                "perf_report_enabled": True,
                "multi_rank_report_enabled": tp > 1,
            },
        }

        config_dict = {
            "framework": framework,
            "model": model,
            "precision": precision,
            "envs": envs,
            "profiler": profiler_cfg,
            "docker_image": docker_image,
            "gpu_arch": gpu_arch,
            "timeout_seconds": timeout_seconds,
            "inferencemax_path": inferencemax_path,
            "hf_cache_path": hf_cache_path,
            "benchmark_script": benchmark_script,
            "runner_type": runner_type,
        }

        if "_resolved" in envs:
            config_dict["_resolved"] = envs.pop("_resolved")

        benchmark_config = BenchmarkConfig.from_dict(config_dict)

        gap_platform = "mi355x"
        gap_trace_start = 50.0
        gap_trace_end = 55.0
        if extra_envs:
            gap_platform = extra_envs.get("gap_analysis_platform", gap_platform)
            gap_trace_start = float(extra_envs.get("trace_start_pct", gap_trace_start))
            gap_trace_end = float(extra_envs.get("trace_end_pct", gap_trace_end))

        benchmarker = BenchmarkMode(
            config=benchmark_config,
            output_dir=output_dir,
            run_gap_analysis=torch_profiler,
            gap_analysis_platform=gap_platform,
            trace_start_pct=gap_trace_start,
            trace_end_pct=gap_trace_end,
        )

        result = await benchmarker.run()

        response = result.to_dict()
        response["summary_text"] = result.get_summary()
        return json.dumps(response, indent=2, default=str)

    except Exception as e:
        logger.exception(f"Benchmark failed: {e}")
        return json.dumps({
            "error": str(e),
            "framework": framework,
            "model": model,
        })


# =============================================================================
# Tool 9: list_benchmark_images
# =============================================================================
@mcp.tool()
def list_benchmark_images(
    framework: Optional[str] = None,
) -> str:
    """
    List available Docker images for benchmarking.

    Shows the framework -> GPU architecture -> Docker image mapping used
    by benchmark mode to auto-select containers.

    Args:
        framework: Filter by framework ("vllm" or "sglang"). If None, list all.

    Returns:
        JSON with image mapping: { framework: { gpu_arch: docker_image } }
    """
    from ..modes.benchmark import ImageSelector

    try:
        selector = ImageSelector()
        images = selector.list_available_images(framework=framework)

        runner_info = {}
        for fw, arch_map in images.items():
            runner_info[fw] = {}
            for arch, image in arch_map.items():
                try:
                    runner = selector.get_runner_type(arch)
                except (ValueError, Exception):
                    runner = "unknown"
                runner_info[fw][arch] = {
                    "image": image,
                    "runner_type": runner,
                }

        return json.dumps({
            "images": images,
            "details": runner_info,
        }, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e)})


# =============================================================================
# Tool 10: list_benchmark_results
# =============================================================================
@mcp.tool()
def list_benchmark_results(
    output_dir: str = "./results",
    limit: int = 20,
) -> str:
    """
    List previous benchmark runs and their summary results.

    Scans the output directory for benchmark workspaces and returns a
    summary of each run (framework, model, status, throughput, latency).

    Args:
        output_dir: Base directory where benchmark results are stored (default: "./results")
        limit: Maximum number of results to return, most recent first (default: 20)

    Returns:
        JSON with list of benchmark runs, each containing:
        - workspace: directory path
        - timestamp: extracted from directory name
        - framework: vllm or sglang
        - config: benchmark configuration snapshot
        - metrics: throughput and latency summary (if available)
        - has_torch_trace: whether torch traces exist
        - has_tracelens: whether TraceLens output exists
    """
    from ..modes.benchmark import WorkspaceManager

    try:
        workspaces = WorkspaceManager.list_workspaces(base_dir=output_dir)
        runs = []

        for ws_path in workspaces[:limit]:
            ws = Path(ws_path)
            entry: Dict[str, Any] = {
                "workspace": str(ws),
                "name": ws.name,
            }

            # Extract framework and timestamp from directory name
            # Format: benchmark_{framework}_{timestamp}
            parts = ws.name.split("_", 2)
            if len(parts) >= 3:
                entry["framework"] = parts[1]
                entry["timestamp"] = parts[2]

            # Read config snapshot
            config_file = ws / "config.yaml"
            if config_file.exists():
                try:
                    with open(config_file) as f:
                        entry["config"] = yaml.safe_load(f) or {}
                except Exception:
                    entry["config"] = None

            # Read benchmark report for summary metrics
            report_file = ws / "benchmark_report.json"
            if report_file.exists():
                try:
                    with open(report_file) as f:
                        report = json.load(f)
                    entry["success"] = report.get("success", False)
                    entry["model"] = report.get("model", "")
                    entry["execution_time"] = report.get("execution_time", 0)
                    entry["throughput"] = report.get("throughput")
                    entry["latency"] = report.get("latency")
                    entry["top_bottlenecks"] = report.get("top_bottlenecks", [])[:5]
                    entry["errors"] = report.get("errors", [])
                except Exception:
                    entry["report_error"] = "Failed to parse benchmark_report.json"
            else:
                entry["success"] = None

            # Check for trace and analysis artifacts
            entry["has_torch_trace"] = (ws / "torch_trace").exists() and any(
                (ws / "torch_trace").iterdir()
            ) if (ws / "torch_trace").exists() else False
            entry["has_tracelens"] = (
                (ws / "tracelens_rank0_csvs").exists()
                or (ws / "tracelens_collective_csvs").exists()
            )

            runs.append(entry)

        return json.dumps({
            "output_dir": output_dir,
            "total_found": len(workspaces),
            "showing": len(runs),
            "runs": runs,
        }, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e)})


# =============================================================================
# Tool 11: get_benchmark_result
# =============================================================================
@mcp.tool()
def get_benchmark_result(
    workspace_dir: str,
    include_kernel_summary: bool = True,
    include_raw_result: bool = False,
    include_tracelens_files: bool = True,
) -> str:
    """
    Read detailed results from a specific benchmark run.

    Loads all available data from a benchmark workspace directory
    including the report, config, kernel summary, and TraceLens output file listing.

    Args:
        workspace_dir: Path to the benchmark workspace directory
        include_kernel_summary: Include per-kernel profiling breakdown (default: True)
        include_raw_result: Include raw InferenceMAX JSON output (default: False)
        include_tracelens_files: List TraceLens output files (default: True)

    Returns:
        JSON with full benchmark details:
        - config: benchmark configuration
        - success, framework, model
        - throughput, latency metrics
        - kernel_summary: per-kernel time/percentage/calls
        - tracelens_files: list of TraceLens output file paths
        - errors
    """
    try:
        ws = Path(workspace_dir)
        if not ws.exists():
            return json.dumps({"error": f"Workspace not found: {workspace_dir}"})

        result: Dict[str, Any] = {"workspace": str(ws)}

        # Load config
        config_file = ws / "config.yaml"
        if config_file.exists():
            with open(config_file) as f:
                result["config"] = yaml.safe_load(f)

        # Load main report
        report_file = ws / "benchmark_report.json"
        if report_file.exists():
            with open(report_file) as f:
                report = json.load(f)

            result["success"] = report.get("success", False)
            result["framework"] = report.get("framework", "")
            result["model"] = report.get("model", "")
            result["execution_time"] = report.get("execution_time", 0)
            result["throughput"] = report.get("throughput")
            result["latency"] = report.get("latency")
            result["top_bottlenecks"] = report.get("top_bottlenecks", [])
            result["errors"] = report.get("errors", [])

            if include_kernel_summary:
                result["kernel_summary"] = report.get("kernel_summary", [])

            if include_raw_result:
                # Load raw InferenceMAX result
                raw_file = ws / "inferencemax_result.json"
                if raw_file.exists():
                    with open(raw_file) as f:
                        result["raw_inferencemax_result"] = json.load(f)
        else:
            result["error"] = "benchmark_report.json not found in workspace"

        # Load summary text
        summary_file = ws / "summary.txt"
        if summary_file.exists():
            with open(summary_file) as f:
                result["summary_text"] = f.read()

        # List TraceLens outputs
        if include_tracelens_files:
            tracelens_files: Dict[str, List[str]] = {}

            rank0_dir = ws / "tracelens_rank0_csvs"
            if rank0_dir.exists():
                tracelens_files["rank0_csvs"] = sorted(
                    str(f) for f in rank0_dir.iterdir() if f.is_file()
                )

            collective_dir = ws / "tracelens_collective_csvs"
            if collective_dir.exists():
                tracelens_files["collective_csvs"] = sorted(
                    str(f) for f in collective_dir.iterdir() if f.is_file()
                )

            if tracelens_files:
                result["tracelens_files"] = tracelens_files

        # List torch trace files
        trace_dir = ws / "torch_trace"
        if trace_dir.exists():
            result["torch_trace_files"] = sorted(
                str(f) for f in trace_dir.iterdir() if f.is_file()
            )

        return json.dumps(result, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e)})


# =============================================================================
# Tool 12: compare_benchmark_reports
# =============================================================================
@mcp.tool()
async def compare_benchmark_reports(
    workspace_dirs: List[str],
    labels: Optional[List[str]] = None,
    output_dir: str = "./results/comparisons",
    export_format: str = "csv",
) -> str:
    """
    Compare TraceLens performance reports from multiple benchmark runs.

    Uses TraceLens_compare_perf_reports_pytorch to generate a side-by-side
    comparison of kernel-level performance across different benchmark runs.
    Useful for A/B testing framework versions, models, or configurations.

    Requires at least 2 benchmark workspaces that have TraceLens rank0 CSV output.

    Args:
        workspace_dirs: List of benchmark workspace directories to compare (minimum 2)
        labels: Display labels for each run (e.g., ["baseline", "optimized"]).
                If None, workspace directory names are used.
        output_dir: Directory for comparison output files (default: "./results/comparisons")
        export_format: "csv" or "excel" (default: "csv")

    Returns:
        JSON with comparison results:
        - output_files: list of generated comparison CSV/Excel files
        - run_summaries: throughput/latency summary for each run
        - errors: any errors during comparison
    """
    import asyncio
    from ..modes.benchmark.config import TraceLensConfig
    from ..modes.benchmark.tracelens import TraceLensAnalyzer

    try:
        if len(workspace_dirs) < 2:
            return json.dumps({"error": "At least 2 workspace directories required"})

        report_dirs = []
        run_summaries = []
        for i, ws_path in enumerate(workspace_dirs):
            ws = Path(ws_path)
            rank0_dir = ws / "tracelens_rank0_csvs"
            if not rank0_dir.exists():
                return json.dumps({
                    "error": f"No TraceLens rank0 CSVs found in {ws_path}. "
                             f"Run benchmark with tracelens=True first.",
                })
            report_dirs.append(rank0_dir)

            summary: Dict[str, Any] = {
                "workspace": str(ws),
                "label": labels[i] if labels and i < len(labels) else ws.name,
            }
            report_file = ws / "benchmark_report.json"
            if report_file.exists():
                with open(report_file) as f:
                    report = json.load(f)
                summary["framework"] = report.get("framework", "")
                summary["model"] = report.get("model", "")
                summary["throughput"] = report.get("throughput")
                summary["latency"] = report.get("latency")
            run_summaries.append(summary)

        tl_config = TraceLensConfig(
            enabled=True,
            export_format=export_format,
        )

        analyzer = TraceLensAnalyzer(tl_config)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        resolved_labels = labels or [ws.name for ws in (Path(d) for d in workspace_dirs)]

        def _sync_compare():
            return analyzer.compare_reports(
                report_dirs=report_dirs,
                output_dir=output_path,
                labels=resolved_labels,
            )

        comparison = await asyncio.to_thread(_sync_compare)

        return json.dumps({
            "success": comparison.get("error") is None,
            "output_dir": str(output_path),
            "output_files": comparison.get("files", []),
            "run_summaries": run_summaries,
            "errors": [comparison["error"]] if comparison.get("error") else [],
        }, indent=2)

    except Exception as e:
        logger.exception(f"Benchmark comparison failed: {e}")
        return json.dumps({"error": str(e)})


# =============================================================================
# Tool 13: gap_analysis
# =============================================================================
@mcp.tool()
def gap_analysis(
    model: Optional[str] = None,
    framework: Optional[str] = None,
    platform: str = "mi355x",
    workspace_dir: Optional[str] = None,
    trace_dir: Optional[str] = None,
    kernel_csv: Optional[str] = None,
    trace_data: Optional[Dict[str, Any]] = None,
    rocprof_file: Optional[str] = None,
    trace_start_pct: float = 50.0,
    trace_end_pct: float = 55.0,
    output_format: str = "markdown",
    top_n: int = 50,
    custom_categories: Optional[Dict[str, Any]] = None,
    output_file: Optional[str] = None,
) -> str:
    """
    General-purpose kernel gap analysis - categorize kernels and identify bottlenecks.

    Accepts kernel profiling data from multiple sources and produces a categorized
    gap analysis report matching the format used by workloads-inference-dev dashboards.

    Data sources (use ONE):
    - workspace_dir: Path to a Magpie benchmark workspace (reads traces + config automatically)
    - trace_dir: Path to directory with torch profiler .json/.json.gz trace files
    - kernel_csv: Path to kernel stats CSV (Name, Calls, Self CUDA total (us), Avg time (us), % Total)
    - trace_data: Dict with 'kernel_profile' list containing kernel data
    - rocprof_file: Path to rocprof CSV output file

    Shows:
    - Category breakdown (GEMM, attention, MoE, norm, activation, comm, etc.)
    - Per-category: total time, % of total, kernel count, severity
    - Top N kernels with categorization
    - Bottleneck severity (CRITICAL/HIGH/MEDIUM/LOW)
    - Per-category kernel detail

    Args:
        model: Model name for report header
        framework: Framework name (vllm, sglang)
        platform: GPU platform for kernel categorization patterns (mi355x, mi300x, b200)
        workspace_dir: Magpie benchmark workspace directory
        trace_dir: Directory with torch profiler trace files
        kernel_csv: Path to kernel stats CSV file
        trace_data: Dict with 'kernel_profile' list
        rocprof_file: Path to rocprof CSV output
        trace_start_pct: Trace clamp start percentage 0-100 (default: 50)
        trace_end_pct: Trace clamp end percentage 0-100 (default: 55)
        output_format: 'markdown', 'json', or 'csv' (default: markdown)
        top_n: Number of top kernels to include (default: 50)
        custom_categories: Custom category patterns {category: [patterns]}
        output_file: Optional file path to save the report
    """
    from ..modes.benchmark.gap_analysis import GapAnalysisReport
    from ..modes.benchmark.trace_processor import (
        process_trace_directory,
        read_kernel_stats_csv,
    )

    try:
        reporter = GapAnalysisReport(
            platform=platform,
            top_n=top_n,
        )

        result = None
        metadata: Dict[str, Any] = {}

        # Source 1: Magpie benchmark workspace
        if workspace_dir:
            result = reporter.analyze_from_workspace(
                workspace_dir,
                start_pct=trace_start_pct,
                end_pct=trace_end_pct,
            )

        # Source 2: Trace directory
        elif trace_dir:
            result = reporter.analyze_from_traces(
                trace_dir,
                start_pct=trace_start_pct,
                end_pct=trace_end_pct,
                model=model or "",
                framework=framework or "",
            )

        # Source 3: Kernel stats CSV
        elif kernel_csv:
            result = reporter.analyze_from_csv(
                kernel_csv,
                model=model or "",
                framework=framework or "",
            )

        # Source 4: trace_data dict (from other MCP tools)
        elif trace_data and "kernel_profile" in trace_data:
            kernel_stats = []
            for kp in trace_data["kernel_profile"]:
                kernel_stats.append({
                    "name": kp.get("name", kp.get("Name", "")),
                    "calls": int(kp.get("calls", kp.get("Calls", 0))),
                    "self_cuda_total_us": float(
                        kp.get("dur", kp.get("self_cuda_total_us",
                               kp.get("DurationNs", 0) / 1000.0))
                    ),
                    "avg_time_us": float(kp.get("avg_time_us", 0)),
                    "total_pct": float(kp.get("total_pct", kp.get("Percentage", 0))),
                })
            # Recompute percentages if not provided
            total_time = sum(k["self_cuda_total_us"] for k in kernel_stats)
            if total_time > 0:
                for k in kernel_stats:
                    if k["total_pct"] == 0:
                        k["total_pct"] = (k["self_cuda_total_us"] / total_time) * 100.0
                    if k["avg_time_us"] == 0 and k["calls"] > 0:
                        k["avg_time_us"] = k["self_cuda_total_us"] / k["calls"]

            result = reporter.analyze(
                kernel_stats,
                model=model or "",
                framework=framework or "",
            )

        # Source 5: rocprof CSV
        elif rocprof_file:
            from pathlib import Path as _Path
            kernel_stats = read_kernel_stats_csv(_Path(rocprof_file))
            result = reporter.analyze(
                kernel_stats,
                model=model or "",
                framework=framework or "",
            )

        else:
            return json.dumps({
                "error": "No data source provided. Use one of: workspace_dir, "
                         "trace_dir, kernel_csv, trace_data, or rocprof_file."
            })

        if "error" in result:
            return json.dumps(result)

        # Format output
        if output_format == "markdown":
            md = GapAnalysisReport.to_markdown(result)
            if output_file:
                from pathlib import Path as _Path
                _Path(output_file).parent.mkdir(parents=True, exist_ok=True)
                _Path(output_file).write_text(md)
                result["saved_to"] = output_file
            return md

        elif output_format == "csv":
            if output_file:
                from pathlib import Path as _Path
                GapAnalysisReport.to_csv(result, _Path(output_file))
                return json.dumps({
                    "success": True,
                    "files": {
                        "categories": output_file + ".categories.csv",
                        "kernels": output_file + ".kernels.csv",
                    },
                    "summary": result.get("summary", {}),
                })
            return json.dumps(result, indent=2, default=str)

        else:  # json
            return json.dumps(result, indent=2, default=str)

    except Exception as e:
        logger.exception(f"Gap analysis failed: {e}")
        return json.dumps({"error": str(e)})


# =============================================================================
# Tool 14: resolve_model_config
# =============================================================================
@mcp.tool()
def resolve_model_config(
    model_name: str,
    platform: str = "mi355x",
    framework: Optional[str] = None,
    isl: int = 1024,
    osl: int = 1024,
    concurrency: int = 32,
    tp: Optional[int] = None,
) -> str:
    """
    Resolve a model name to a complete benchmark configuration.

    Looks up the model in the Magpie model registry (configs/model_registry.yaml)
    and returns the full configuration needed to run a benchmark, including
    Docker image, HF model path, framework, env vars, and server arguments.

    Use this to find the right settings for a model before calling benchmark().

    Args:
        model_name: Model key from registry (e.g., "Kimi-K2-Thinking-MXFP4",
                     "DeepSeek-R1-0528-FP8", "Llama-3-1-405B-Instruct-FP8")
        platform: Target platform ("mi355x", "mi300x", "b200", "gfx950", "gfx942")
        framework: Optional framework override. If None, uses the model's default.
        isl: Input sequence length (default: 1024)
        osl: Output sequence length (default: 1024)
        concurrency: Request concurrency (default: 32)
        tp: Tensor parallelism override. If None, uses model default.

    Returns:
        JSON with full benchmark configuration:
        - model_name, hf_model, model_type, platform, framework
        - image (Docker), precision, tp, isl_osl options, concurrency options
        - env_vars, server_args
        - benchmark_config: ready-to-use dict for BenchmarkConfig
    """
    from ..modes.benchmark.model_registry import ModelRegistry

    try:
        registry = ModelRegistry()

        resolved = registry.resolve(model_name, platform, framework)

        benchmark_cfg = registry.to_benchmark_config_dict(
            model_name, platform, framework,
            isl=isl, osl=osl, concurrency=concurrency,
            tp_override=tp,
        )

        return json.dumps({
            "resolved": resolved,
            "benchmark_config": benchmark_cfg,
            "usage_hint": (
                f"To benchmark this model, call benchmark() with:\n"
                f"  framework='{resolved['framework']}'\n"
                f"  model='{resolved['hf_model']}'\n"
                f"  precision='{resolved['precision']}'\n"
                f"  docker_image='{resolved['image']}'\n"
                f"  tp={resolved['tp']}\n"
                f"  input_len={isl}, output_len={osl}\n"
                f"  concurrency={concurrency}\n"
                f"  extra_envs={json.dumps(resolved.get('env_vars', {}))}"
            ),
        }, indent=2)

    except KeyError as e:
        return json.dumps({"error": str(e)})
    except Exception as e:
        logger.exception(f"Model config resolution failed: {e}")
        return json.dumps({"error": str(e)})


# =============================================================================
# Tool 15: list_registered_models
# =============================================================================
@mcp.tool()
def list_registered_models(
    platform: Optional[str] = None,
) -> str:
    """
    List all models in the Magpie model registry.

    Shows available models with their supported platforms and default frameworks.
    Use resolve_model_config() to get the full configuration for a specific model.

    Args:
        platform: Optional filter by platform (e.g., "mi355x", "b200")

    Returns:
        JSON with list of models, each with platforms and frameworks available
    """
    from ..modes.benchmark.model_registry import ModelRegistry

    try:
        registry = ModelRegistry()
        models = registry.list_models()
        result = []

        for model_name in models:
            entry: Dict[str, Any] = {"model": model_name}
            platforms = registry.list_platforms(model_name)

            if platform:
                from ..modes.benchmark.model_registry import PLATFORM_ALIASES
                normalized = PLATFORM_ALIASES.get(platform, platform)
                if normalized not in platforms:
                    continue

            entry["platforms"] = {}
            for plat in platforms:
                frameworks = registry.list_frameworks(model_name, plat)
                entry["platforms"][plat] = frameworks

            result.append(entry)

        return json.dumps({
            "total": len(result),
            "models": result,
            "filter_platform": platform,
        }, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e)})


# =============================================================================
# Main Entry Point
# =============================================================================
if __name__ == "__main__":
    mcp.run()
