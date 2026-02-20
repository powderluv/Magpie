###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""
Gap analysis report generator for benchmark mode.

Produces categorized kernel performance reports matching the format used by
workloads-inference-dev Grafana dashboards and Excel exports.

Supports:
- Kernel categorization by functional area (GEMM, attention, MoE, etc.)
- Severity classification (CRITICAL/HIGH/MEDIUM/LOW)
- Category-level aggregation with percentages
- Top-N kernel breakdown per category
- Markdown, CSV, and JSON output formats
- Cross-run comparison (baseline vs optimized)
"""

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .categorizer import KernelCategorizer, get_severity
from .trace_processor import (
    process_trace_directory,
    read_kernel_stats_csv,
)

logger = logging.getLogger(__name__)


class GapAnalysisReport:
    """Generates gap analysis reports from kernel profiling data."""

    def __init__(
        self,
        platform: str = "mi355x",
        categories_path: Optional[str] = None,
        top_n: int = 50,
    ):
        self.platform = platform
        self.categorizer = KernelCategorizer(
            platform=platform,
            categories_path=categories_path,
        )
        self.top_n = top_n

    def analyze(
        self,
        kernel_stats: List[Dict[str, Any]],
        model: str = "",
        framework: str = "",
        config_label: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Run gap analysis on kernel statistics.

        Args:
            kernel_stats: List of kernel stat dicts with keys:
                name, calls, self_cuda_total_us, avg_time_us, total_pct
            model: Model name for the report header
            framework: Framework name (vllm/sglang)
            config_label: Config descriptor (e.g., "1k1k_conc32")
            metadata: Optional metadata (throughput, latency, etc.)

        Returns:
            Complete gap analysis result dict
        """
        categorized = self.categorizer.categorize_kernels(kernel_stats)

        top_kernels = kernel_stats[: self.top_n]
        for k in top_kernels:
            k["category"] = self.categorizer.classify(k.get("name", ""))

        bottlenecks = []
        for cat_name, cat_data in categorized["categories"].items():
            if cat_data["total_pct"] >= 2.0:
                bottlenecks.append({
                    "category": cat_name,
                    "severity": cat_data["severity"],
                    "total_pct": round(cat_data["total_pct"], 2),
                    "total_time_us": round(cat_data["total_time_us"], 2),
                    "kernel_count": cat_data["kernel_count"],
                    "top_kernel": (
                        cat_data["kernels"][0]["name"]
                        if cat_data["kernels"]
                        else ""
                    ),
                })
        bottlenecks.sort(key=lambda x: -x["total_pct"])

        return {
            "model": model,
            "framework": framework,
            "platform": self.platform,
            "config": config_label,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {},
            "summary": {
                "total_kernels": categorized["total_kernels"],
                "total_time_us": round(categorized["total_time_us"], 2),
                "categories_found": len(categorized["categories"]),
                "uncategorized": categorized["uncategorized_count"],
            },
            "categories": categorized["categories"],
            "top_kernels": top_kernels,
            "bottlenecks": bottlenecks,
        }

    def analyze_from_traces(
        self,
        trace_dir: str,
        start_pct: float = 50.0,
        end_pct: float = 55.0,
        model: str = "",
        framework: str = "",
        config_label: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run gap analysis directly from torch profiler trace directory."""
        trace_path = Path(trace_dir)
        kernel_stats = process_trace_directory(trace_path, start_pct, end_pct)
        return self.analyze(
            kernel_stats,
            model=model,
            framework=framework,
            config_label=config_label,
            metadata=metadata,
        )

    def analyze_from_csv(
        self,
        csv_path: str,
        model: str = "",
        framework: str = "",
        config_label: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run gap analysis from a kernel stats CSV file."""
        kernel_stats = read_kernel_stats_csv(Path(csv_path))
        return self.analyze(
            kernel_stats,
            model=model,
            framework=framework,
            config_label=config_label,
            metadata=metadata,
        )

    def analyze_from_workspace(
        self,
        workspace_dir: str,
        start_pct: float = 50.0,
        end_pct: float = 55.0,
    ) -> Dict[str, Any]:
        """
        Run gap analysis from a Magpie benchmark workspace directory.
        Reads config, traces, and benchmark results automatically.
        """
        import yaml

        ws = Path(workspace_dir)
        model = ""
        framework = ""
        config_label = ""
        metadata: Dict[str, Any] = {}

        config_file = ws / "config.yaml"
        if config_file.exists():
            with open(config_file) as f:
                cfg = yaml.safe_load(f) or {}
            model = cfg.get("model", "")
            framework = cfg.get("framework", "")
            envs = cfg.get("envs", {})
            isl = envs.get("ISL", "")
            osl = envs.get("OSL", "")
            conc = envs.get("CONC", "")
            config_label = f"ISL{isl}_OSL{osl}_CONC{conc}"

        report_file = ws / "benchmark_report.json"
        if report_file.exists():
            with open(report_file) as f:
                report = json.load(f)
            metadata["throughput"] = report.get("throughput")
            metadata["latency"] = report.get("latency")

        trace_dir = ws / "torch_trace"
        if trace_dir.exists():
            return self.analyze_from_traces(
                str(trace_dir),
                start_pct=start_pct,
                end_pct=end_pct,
                model=model,
                framework=framework,
                config_label=config_label,
                metadata=metadata,
            )

        csv_files = list(ws.rglob("*kernel_stats*.csv"))
        if csv_files:
            return self.analyze_from_csv(
                str(csv_files[0]),
                model=model,
                framework=framework,
                config_label=config_label,
                metadata=metadata,
            )

        return {
            "error": f"No trace files or kernel stats CSVs found in {workspace_dir}"
        }

    # =========================================================================
    # Output formatters
    # =========================================================================

    @staticmethod
    def to_markdown(result: Dict[str, Any]) -> str:
        """Convert gap analysis result to markdown report."""
        if "error" in result:
            return f"# Gap Analysis Error\n\n{result['error']}\n"

        lines: List[str] = []
        model = result.get("model", "Unknown")
        framework = result.get("framework", "")
        platform = result.get("platform", "")
        config = result.get("config", "")

        lines.append(f"# Gap Analysis: {model}")
        lines.append("")
        lines.append(f"| Field | Value |")
        lines.append(f"|-------|-------|")
        lines.append(f"| **Model** | {model} |")
        lines.append(f"| **Framework** | {framework} |")
        lines.append(f"| **Platform** | {platform} |")
        lines.append(f"| **Config** | {config} |")
        lines.append(f"| **Timestamp** | {result.get('timestamp', '')} |")

        meta = result.get("metadata", {})
        tp = meta.get("throughput")
        if tp and isinstance(tp, dict):
            lines.append(f"| **Output Throughput** | {tp.get('output_throughput', 'N/A')} tok/s |")
            lines.append(f"| **Request Throughput** | {tp.get('request_throughput', 'N/A')} req/s |")
        lat = meta.get("latency")
        if lat and isinstance(lat, dict):
            ttft = lat.get("ttft", {})
            tpot = lat.get("tpot", {})
            if ttft:
                lines.append(f"| **TTFT (mean)** | {ttft.get('mean_ms', 'N/A')} ms |")
            if tpot:
                lines.append(f"| **TPOT (mean)** | {tpot.get('mean_ms', 'N/A')} ms |")
        lines.append("")

        # Category summary table
        lines.append("## Category Breakdown")
        lines.append("")
        lines.append("| Category | Severity | Time (us) | % Total | Kernels | Calls | Top Kernel |")
        lines.append("|----------|----------|-----------|---------|---------|-------|------------|")

        categories = result.get("categories", {})
        for cat_name, cat_data in sorted(
            categories.items(), key=lambda x: -x[1].get("total_pct", 0)
        ):
            severity = cat_data.get("severity", "LOW")
            severity_icon = {
                "CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🟢"
            }.get(severity, "⚪")
            top_kernel = (
                cat_data["kernels"][0]["name"][:60] if cat_data.get("kernels") else "-"
            )
            lines.append(
                f"| **{cat_name}** | {severity_icon} {severity} "
                f"| {cat_data.get('total_time_us', 0):,.0f} "
                f"| {cat_data.get('total_pct', 0):.1f}% "
                f"| {cat_data.get('kernel_count', 0)} "
                f"| {cat_data.get('total_calls', 0):,} "
                f"| `{top_kernel}` |"
            )
        lines.append("")

        # Bottleneck analysis
        bottlenecks = result.get("bottlenecks", [])
        if bottlenecks:
            lines.append("## Bottleneck Analysis")
            lines.append("")
            lines.append("| Severity | Category | % Total | Time (us) | # Kernels | Top Kernel |")
            lines.append("|----------|----------|---------|-----------|-----------|------------|")
            for b in bottlenecks:
                sev = b.get("severity", "LOW")
                lines.append(
                    f"| **{sev}** | {b['category']} "
                    f"| {b['total_pct']:.1f}% "
                    f"| {b['total_time_us']:,.0f} "
                    f"| {b['kernel_count']} "
                    f"| `{b.get('top_kernel', '')[:60]}` |"
                )
            lines.append("")

        # Top kernels table
        top_kernels = result.get("top_kernels", [])
        if top_kernels:
            lines.append(f"## Top {len(top_kernels)} Kernels")
            lines.append("")
            lines.append("| # | Name | Category | Calls | Total (us) | Avg (us) | % Total |")
            lines.append("|---|------|----------|-------|------------|----------|---------|")
            for i, k in enumerate(top_kernels, 1):
                name = k.get("name", "")[:80]
                cat = k.get("category", "other")
                calls = k.get("calls", 0)
                total = k.get("self_cuda_total_us", 0)
                avg = k.get("avg_time_us", 0)
                pct = k.get("total_pct", 0)
                lines.append(
                    f"| {i} | `{name}` | {cat} "
                    f"| {calls:,} | {total:,.0f} | {avg:,.1f} | {pct:.2f}% |"
                )
            lines.append("")

        # Per-category kernel detail
        lines.append("## Per-Category Kernel Detail")
        lines.append("")
        for cat_name, cat_data in sorted(
            categories.items(), key=lambda x: -x[1].get("total_pct", 0)
        ):
            kernels = cat_data.get("kernels", [])
            if not kernels:
                continue
            lines.append(f"### {cat_name.upper()} ({cat_data.get('total_pct', 0):.1f}%)")
            lines.append("")
            lines.append("| Name | Calls | Total (us) | Avg (us) | % Total |")
            lines.append("|------|-------|------------|----------|---------|")
            for k in kernels[:15]:
                lines.append(
                    f"| `{k['name'][:80]}` | {k['calls']:,} "
                    f"| {k['time_us']:,.0f} | {k['avg_us']:,.1f} "
                    f"| {k['pct']:.2f}% |"
                )
            if len(kernels) > 15:
                lines.append(f"| ... and {len(kernels) - 15} more | | | | |")
            lines.append("")

        summary = result.get("summary", {})
        lines.append("---")
        lines.append(
            f"*Total: {summary.get('total_kernels', 0)} unique kernels, "
            f"{summary.get('total_time_us', 0):,.0f} us total GPU time, "
            f"{summary.get('categories_found', 0)} categories, "
            f"{summary.get('uncategorized', 0)} uncategorized*"
        )

        return "\n".join(lines)

    @staticmethod
    def to_csv(result: Dict[str, Any], output_path: Path) -> None:
        """Write gap analysis to CSV files (category summary + full kernel list)."""
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cat_csv = output_path.with_suffix(".categories.csv")
        with open(cat_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Category", "Severity", "Total Time (us)", "% Total",
                "Kernel Count", "Total Calls", "Top Kernel",
            ])
            for cat_name, cat_data in result.get("categories", {}).items():
                top = cat_data["kernels"][0]["name"] if cat_data.get("kernels") else ""
                writer.writerow([
                    cat_name, cat_data.get("severity", ""),
                    cat_data.get("total_time_us", 0),
                    cat_data.get("total_pct", 0),
                    cat_data.get("kernel_count", 0),
                    cat_data.get("total_calls", 0),
                    top,
                ])

        kern_csv = output_path.with_suffix(".kernels.csv")
        with open(kern_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Name", "Category", "Calls", "Self CUDA total (us)",
                "Avg time (us)", "% Total",
            ])
            for k in result.get("top_kernels", []):
                writer.writerow([
                    k.get("name", ""),
                    k.get("category", "other"),
                    k.get("calls", 0),
                    k.get("self_cuda_total_us", 0),
                    k.get("avg_time_us", 0),
                    k.get("total_pct", 0),
                ])

        logger.info(f"Wrote CSV files: {cat_csv}, {kern_csv}")

    @staticmethod
    def to_json(result: Dict[str, Any]) -> str:
        """Convert gap analysis result to JSON string."""
        return json.dumps(result, indent=2, default=str)


def compare_gap_analyses(
    baseline: Dict[str, Any],
    optimized: Dict[str, Any],
) -> str:
    """
    Compare two gap analysis results and produce a markdown diff report.

    Args:
        baseline: Gap analysis result dict (from GapAnalysisReport.analyze)
        optimized: Gap analysis result dict

    Returns:
        Markdown comparison report
    """
    lines = ["# Gap Analysis Comparison", ""]
    lines.append("| Field | Baseline | Optimized |")
    lines.append("|-------|----------|-----------|")
    lines.append(f"| Model | {baseline.get('model', '')} | {optimized.get('model', '')} |")
    lines.append(f"| Framework | {baseline.get('framework', '')} | {optimized.get('framework', '')} |")
    lines.append(f"| Platform | {baseline.get('platform', '')} | {optimized.get('platform', '')} |")
    lines.append(f"| Config | {baseline.get('config', '')} | {optimized.get('config', '')} |")
    lines.append("")

    lines.append("## Category Comparison")
    lines.append("")
    lines.append(
        "| Category | Baseline % | Optimized % | Delta | Baseline (us) | Optimized (us) | Speedup |"
    )
    lines.append(
        "|----------|-----------|------------|-------|--------------|----------------|---------|"
    )

    base_cats = baseline.get("categories", {})
    opt_cats = optimized.get("categories", {})
    all_cats = sorted(set(list(base_cats.keys()) + list(opt_cats.keys())))

    for cat in all_cats:
        b = base_cats.get(cat, {})
        o = opt_cats.get(cat, {})
        b_pct = b.get("total_pct", 0)
        o_pct = o.get("total_pct", 0)
        b_time = b.get("total_time_us", 0)
        o_time = o.get("total_time_us", 0)
        delta = o_pct - b_pct
        speedup = b_time / o_time if o_time > 0 else 0
        delta_str = f"{delta:+.1f}%"
        speedup_str = f"{speedup:.2f}x" if speedup > 0 else "N/A"
        lines.append(
            f"| **{cat}** | {b_pct:.1f}% | {o_pct:.1f}% | {delta_str} "
            f"| {b_time:,.0f} | {o_time:,.0f} | {speedup_str} |"
        )

    lines.append("")

    b_total = baseline.get("summary", {}).get("total_time_us", 0)
    o_total = optimized.get("summary", {}).get("total_time_us", 0)
    overall_speedup = b_total / o_total if o_total > 0 else 0
    lines.append(f"**Overall GPU time**: {b_total:,.0f} us → {o_total:,.0f} us "
                 f"({overall_speedup:.2f}x speedup)")

    return "\n".join(lines)
