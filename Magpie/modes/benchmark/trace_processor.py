###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""
Trace processor for benchmark mode.

Processes PyTorch profiler traces (Chrome trace JSON format) to extract
kernel statistics and optionally clamp traces to a time window.
Ported from workloads-inference-dev/.github/scripts/gen_kstats_clamped_traces.py.
"""

import csv
import gzip
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

KERNEL_CATEGORIES = {"kernel", "gpu", "cuda"}
IGNORE_CATEGORIES = {"gpu_user_annotation"}


def _filter_event(event: Dict[str, Any]) -> bool:
    """Check if a trace event is a GPU kernel we should count."""
    cat = event.get("cat", "")
    if not cat:
        return False
    cats = set(c.strip() for c in cat.split(","))
    if cats & IGNORE_CATEGORIES:
        return False
    return bool(cats & KERNEL_CATEGORIES)


def load_trace_events(trace_path: Path) -> List[Dict[str, Any]]:
    """Load events from a trace file (.json or .json.gz)."""
    if trace_path.suffix == ".gz" or trace_path.name.endswith(".json.gz"):
        with gzip.open(trace_path, "rt") as f:
            data = json.load(f)
    else:
        with open(trace_path) as f:
            data = json.load(f)

    if isinstance(data, dict):
        return data.get("traceEvents", [])
    if isinstance(data, list):
        return data
    return []


def extract_kernel_stats(
    events: List[Dict[str, Any]],
    start_pct: float = 0.0,
    end_pct: float = 100.0,
) -> List[Dict[str, Any]]:
    """
    Extract kernel statistics from trace events with optional time clamping.

    Args:
        events: List of Chrome trace events
        start_pct: Start of time window as percentage (0-100)
        end_pct: End of time window as percentage (0-100)

    Returns:
        List of dicts: [{name, calls, self_cuda_total_us, avg_time_us, total_pct}]
        sorted by total time descending.
    """
    kernel_events = [e for e in events if _filter_event(e) and "dur" in e]
    if not kernel_events:
        return []

    timestamps = [e.get("ts", 0) for e in kernel_events]
    min_ts = min(timestamps)
    max_ts = max(timestamps)
    span = max_ts - min_ts
    if span <= 0:
        span = 1

    clamp_start = min_ts + span * (start_pct / 100.0)
    clamp_end = min_ts + span * (end_pct / 100.0)

    agg: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"total_us": 0.0, "calls": 0})
    for e in kernel_events:
        ts = e.get("ts", 0)
        if ts < clamp_start or ts > clamp_end:
            continue
        name = e.get("name", "unknown")
        dur = e.get("dur", 0)
        agg[name]["total_us"] += dur
        agg[name]["calls"] += 1

    total_self_time = sum(v["total_us"] for v in agg.values())
    if total_self_time <= 0:
        total_self_time = 1.0

    results = []
    for name, data in agg.items():
        calls = data["calls"]
        total_us = data["total_us"]
        results.append({
            "name": name,
            "calls": calls,
            "self_cuda_total_us": round(total_us, 2),
            "avg_time_us": round(total_us / calls, 2) if calls > 0 else 0.0,
            "total_pct": round((total_us / total_self_time) * 100.0, 4),
        })

    results.sort(key=lambda x: -x["self_cuda_total_us"])
    return results


def process_trace_file(
    trace_path: Path,
    start_pct: float = 0.0,
    end_pct: float = 100.0,
) -> List[Dict[str, Any]]:
    """Process a single trace file and return kernel stats."""
    events = load_trace_events(trace_path)
    return extract_kernel_stats(events, start_pct, end_pct)


def process_trace_directory(
    trace_dir: Path,
    start_pct: float = 0.0,
    end_pct: float = 100.0,
    output_csv: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    Process all trace files in a directory and return combined kernel stats.

    Args:
        trace_dir: Directory containing .json or .json.gz trace files
        start_pct: Trace clamp start percentage
        end_pct: Trace clamp end percentage
        output_csv: Optional path to write kernel stats CSV

    Returns:
        Merged kernel stats list
    """
    all_stats: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"total_us": 0.0, "calls": 0}
    )

    patterns = ["*.json", "*.json.gz", "*.trace.json.gz"]
    trace_files = []
    for pattern in patterns:
        trace_files.extend(trace_dir.rglob(pattern))

    trace_files = list(set(trace_files))

    if not trace_files:
        logger.warning(f"No trace files found in {trace_dir}")
        return []

    logger.info(f"Processing {len(trace_files)} trace files from {trace_dir}")

    for tf in trace_files:
        try:
            stats = process_trace_file(tf, start_pct, end_pct)
            for entry in stats:
                name = entry["name"]
                all_stats[name]["total_us"] += entry["self_cuda_total_us"]
                all_stats[name]["calls"] += entry["calls"]
        except Exception as e:
            logger.warning(f"Failed to process {tf}: {e}")

    total_self_time = sum(v["total_us"] for v in all_stats.values())
    if total_self_time <= 0:
        total_self_time = 1.0

    results = []
    for name, data in all_stats.items():
        calls = data["calls"]
        total_us = data["total_us"]
        results.append({
            "name": name,
            "calls": calls,
            "self_cuda_total_us": round(total_us, 2),
            "avg_time_us": round(total_us / calls, 2) if calls > 0 else 0.0,
            "total_pct": round((total_us / total_self_time) * 100.0, 4),
        })

    results.sort(key=lambda x: -x["self_cuda_total_us"])

    if output_csv:
        write_kernel_stats_csv(results, output_csv)

    return results


def write_kernel_stats_csv(
    stats: List[Dict[str, Any]], output_path: Path
) -> None:
    """Write kernel stats to CSV matching workloads-inference-dev format."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Calls", "Self CUDA total (us)", "Avg time (us)", "% Total"])
        for entry in stats:
            writer.writerow([
                entry["name"],
                entry["calls"],
                entry["self_cuda_total_us"],
                entry["avg_time_us"],
                entry["total_pct"],
            ])
    logger.info(f"Wrote kernel stats to {output_path}")


def read_kernel_stats_csv(csv_path: Path) -> List[Dict[str, Any]]:
    """Read kernel stats from CSV produced by workloads-inference-dev or this module."""
    results = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            results.append({
                "name": row.get("Name", row.get("name", "")),
                "calls": int(row.get("Calls", row.get("calls", 0))),
                "self_cuda_total_us": float(
                    row.get("Self CUDA total (us)", row.get("self_cuda_total_us", 0))
                ),
                "avg_time_us": float(
                    row.get("Avg time (us)", row.get("avg_time_us", 0))
                ),
                "total_pct": float(
                    row.get("% Total", row.get("total_pct", 0))
                ),
            })
    return results
