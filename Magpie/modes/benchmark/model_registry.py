###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""
Model registry for benchmark mode.

Resolves model names to full benchmark configurations including
Docker image, HF model path, framework settings, ISL/OSL, TP,
concurrency, and model-specific server arguments.

Registry data is loaded from configs/model_registry.yaml.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)

REGISTRY_FILE = Path(__file__).parent.parent.parent / "configs" / "model_registry.yaml"

PLATFORM_ALIASES = {
    "gfx950": "mi355x",
    "gfx942": "mi300x",
    "mi350x": "mi355x",
    "mi350": "mi355x",
    "sm_90": "b200",
    "sm_100": "b200",
    "h100": "b200",
}


class ModelRegistry:
    """Resolves model names to full benchmark configurations."""

    def __init__(self, registry_path: Optional[str] = None):
        path = Path(registry_path) if registry_path else REGISTRY_FILE
        self._data: Dict[str, Any] = {}
        self._defaults: Dict[str, Any] = {}
        if path.exists():
            with open(path) as f:
                raw = yaml.safe_load(f) or {}
            self._defaults = raw.pop("defaults", {})
            self._data = raw
        else:
            logger.warning(f"Model registry not found: {path}")

    def list_models(self) -> List[str]:
        return sorted(self._data.keys())

    def list_platforms(self, model_name: str) -> List[str]:
        entry = self._data.get(model_name, {})
        return sorted(entry.get("platforms", {}).keys())

    def list_frameworks(self, model_name: str, platform: str) -> List[str]:
        platform = PLATFORM_ALIASES.get(platform, platform)
        entry = self._data.get(model_name, {})
        plat_data = entry.get("platforms", {}).get(platform, {})
        return sorted(plat_data.keys())

    def resolve(
        self,
        model_name: str,
        platform: str,
        framework: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Resolve model name + platform to a complete benchmark configuration.

        Args:
            model_name: Key from model_registry.yaml (e.g. "Kimi-K2-Thinking-MXFP4")
            platform: Target platform (e.g. "mi355x", "gfx950", "b200")
            framework: Optional framework override. If None, uses the default.

        Returns:
            Dict with: model_name, hf_model, model_type, platform, framework,
                        image, precision, tp, isl_osl, concurrency,
                        env_vars, server_args, random_range_ratio

        Raises:
            KeyError: If model/platform/framework not found
        """
        platform = PLATFORM_ALIASES.get(platform, platform)

        entry = self._data.get(model_name)
        if not entry:
            available = ", ".join(self.list_models()[:20])
            raise KeyError(
                f"Model '{model_name}' not in registry. "
                f"Available: {available}"
            )

        plat_data = entry.get("platforms", {}).get(platform)
        if not plat_data:
            available = ", ".join(entry.get("platforms", {}).keys())
            raise KeyError(
                f"Platform '{platform}' not available for '{model_name}'. "
                f"Available: {available}"
            )

        if framework:
            fw_data = plat_data.get(framework)
            if not fw_data:
                available = ", ".join(plat_data.keys())
                raise KeyError(
                    f"Framework '{framework}' not available for "
                    f"'{model_name}' on '{platform}'. Available: {available}"
                )
        else:
            # Pick the default framework
            framework = None
            fw_data = None
            for fw_name, fw_cfg in plat_data.items():
                if fw_cfg.get("default", False):
                    framework = fw_name
                    fw_data = fw_cfg
                    break
            if not fw_data:
                framework = next(iter(plat_data))
                fw_data = plat_data[framework]

        hf_model = fw_data.get("hf_model_override") or entry.get("hf_model", "")

        return {
            "model_name": model_name,
            "hf_model": hf_model,
            "model_type": entry.get("model_type", "llm"),
            "platform": platform,
            "framework": framework,
            "image": fw_data.get("image", ""),
            "precision": fw_data.get("precision", "fp8"),
            "tp": fw_data.get("tp", 8),
            "isl_osl": fw_data.get("isl_osl", [[1024, 1024]]),
            "concurrency": fw_data.get("concurrency", [32]),
            "env_vars": fw_data.get("env_vars", {}),
            "server_args": fw_data.get("server_args", {}),
            "random_range_ratio": self._defaults.get("random_range_ratio", 0.8),
        }

    def to_benchmark_config_dict(
        self,
        model_name: str,
        platform: str,
        framework: Optional[str] = None,
        isl: int = 1024,
        osl: int = 1024,
        concurrency: int = 32,
        tp_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Resolve model and produce a dict ready for BenchmarkConfig.from_dict().

        Args:
            model_name: Registry model key
            platform: Target platform
            framework: Optional framework override
            isl: Input sequence length
            osl: Output sequence length
            concurrency: Request concurrency
            tp_override: Override tensor parallelism

        Returns:
            Dict compatible with BenchmarkConfig.from_dict()
        """
        resolved = self.resolve(model_name, platform, framework)

        tp = tp_override if tp_override is not None else resolved["tp"]
        env_vars = dict(resolved.get("env_vars", {}))

        envs = {
            "TP": tp,
            "CONC": concurrency,
            "ISL": isl,
            "OSL": osl,
            "RANDOM_RANGE_RATIO": resolved["random_range_ratio"],
        }
        envs.update(env_vars)

        return {
            "framework": resolved["framework"],
            "model": resolved["hf_model"],
            "precision": resolved["precision"],
            "envs": envs,
            "docker_image": resolved["image"],
            "profiler": {
                "torch_profiler": {"enabled": True},
                "system_profiler": {"enabled": False},
                "tracelens": {"enabled": False},
            },
            "timeout_seconds": 3600.0,
            "runner_type": None,
            "benchmark_script": None,
            "_resolved": resolved,
        }
