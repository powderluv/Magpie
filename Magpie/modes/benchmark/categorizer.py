###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""
Kernel categorization engine for gap analysis.

Categorizes GPU kernels by name patterns into functional categories
(attention, GEMM, MoE, norm, etc.) using fnmatch-style glob matching.
Patterns are loaded from kernel_categories.yaml.
"""

import logging
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

logger = logging.getLogger(__name__)

CATEGORIES_FILE = Path(__file__).parent / "kernel_categories.yaml"

CATEGORY_ORDER = [
    "gemm", "attention", "moe", "comm", "norm", "activation",
    "quantize", "sampling", "embedding", "copy", "other",
]

SEVERITY_THRESHOLDS = {
    "CRITICAL": 10.0,
    "HIGH": 5.0,
    "MEDIUM": 2.0,
    "LOW": 0.0,
}


def _load_patterns(categories_path: Optional[str] = None) -> Dict[str, Any]:
    path = Path(categories_path) if categories_path else CATEGORIES_FILE
    if not path.exists():
        logger.warning(f"Kernel categories file not found: {path}")
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _resolve_platform(platform: str) -> str:
    """Normalize platform name to match YAML keys."""
    mapping = {
        "mi355x": "mi355x",
        "mi350x": "mi355x",
        "mi350": "mi355x",
        "gfx950": "mi355x",
        "mi300x": "mi300x",
        "gfx942": "mi300x",
        "b200": "b200",
        "h100": "b200",
        "sm_90": "b200",
        "sm_100": "b200",
    }
    return mapping.get(platform.lower(), "generic")


def _get_patterns_for_platform(
    category_data: Dict[str, str], platform_key: str
) -> List[str]:
    raw = category_data.get(platform_key) or category_data.get("generic", "")
    if not raw:
        return []
    return [p.strip() for p in raw.split(",") if p.strip()]


def classify_kernel(
    kernel_name: str,
    patterns_by_category: Dict[str, List[str]],
) -> str:
    name_lower = kernel_name.lower()
    for category in CATEGORY_ORDER:
        if category == "other":
            continue
        for pattern in patterns_by_category.get(category, []):
            if fnmatch(name_lower, pattern.lower()):
                return category
    return "other"


def get_severity(pct: float) -> str:
    for level, threshold in SEVERITY_THRESHOLDS.items():
        if pct >= threshold:
            return level
    return "LOW"


class KernelCategorizer:
    """Categorizes kernels into functional groups for gap analysis."""

    def __init__(
        self,
        platform: str = "mi355x",
        categories_path: Optional[str] = None,
    ):
        self.platform_key = _resolve_platform(platform)
        raw = _load_patterns(categories_path)
        default_cats = raw.get("default", {})

        self._patterns: Dict[str, List[str]] = {}
        for cat_name, cat_data in default_cats.items():
            if isinstance(cat_data, dict):
                self._patterns[cat_name] = _get_patterns_for_platform(
                    cat_data, self.platform_key
                )

    def classify(self, kernel_name: str) -> str:
        return classify_kernel(kernel_name, self._patterns)

    def categorize_kernels(
        self,
        kernels: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Categorize a flat list of kernels and produce aggregated stats.

        Args:
            kernels: List of dicts with keys: name, calls, time_us (or time_ms),
                     percent (or total_pct).

        Returns:
            Dict with:
              categories: {cat: {total_time_us, total_pct, kernel_count, severity, kernels}}
              uncategorized_count: int
              total_time_us: float
        """
        categories: Dict[str, Dict[str, Any]] = {}
        total_time = 0.0

        for k in kernels:
            name = k.get("name", "")
            time_us = k.get("self_cuda_total_us") or k.get("time_us", 0.0)
            if time_us == 0.0 and k.get("time_ms", 0.0) > 0:
                time_us = k["time_ms"] * 1000.0
            calls = k.get("calls", 0)
            pct = k.get("total_pct") or k.get("percent", 0.0)

            cat = self.classify(name)
            if cat not in categories:
                categories[cat] = {
                    "total_time_us": 0.0,
                    "total_pct": 0.0,
                    "kernel_count": 0,
                    "total_calls": 0,
                    "kernels": [],
                }
            categories[cat]["total_time_us"] += time_us
            categories[cat]["total_pct"] += pct
            categories[cat]["kernel_count"] += 1
            categories[cat]["total_calls"] += calls
            categories[cat]["kernels"].append({
                "name": name,
                "calls": calls,
                "time_us": time_us,
                "pct": pct,
                "avg_us": time_us / calls if calls > 0 else 0.0,
            })
            total_time += time_us

        for cat_data in categories.values():
            cat_data["severity"] = get_severity(cat_data["total_pct"])
            cat_data["kernels"].sort(key=lambda x: -x["time_us"])

        sorted_cats = {}
        for cat in CATEGORY_ORDER:
            if cat in categories:
                sorted_cats[cat] = categories[cat]
        for cat in categories:
            if cat not in sorted_cats:
                sorted_cats[cat] = categories[cat]

        return {
            "categories": sorted_cats,
            "uncategorized_count": categories.get("other", {}).get("kernel_count", 0),
            "total_time_us": total_time,
            "total_kernels": len(kernels),
        }
