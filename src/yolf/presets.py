# Copyright 2026 Anonymous Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Named, reproducible configuration presets.

Presets are *defaults*, not magic: explicit request/API values always win.  The
``campaign_v3`` preset captures the settings used by the reported v3 benchmark
campaign so a reader can reproduce that operating point without hand-editing
YAML.  Scientific caveats for that campaign are documented in
``docs-src/benchmarking.md``.
"""

from typing import Any, Dict, Mapping

from yolf.errors import ConfigurationError

PRESETS: Dict[str, Dict[str, Any]] = {
    "default": {},
    # Operating point used by the 2026-10 v3 campaign: low candidate
    # confidence, fusion IoU 0.65, base-pass IoU 0.25, projection kernel.
    "campaign_v3": {
        "confidence": 0.01,
        "threshold": 0.65,
        "base_pass_iou": 0.25,
        "gnms_mode": "projection",
    },
    # Explicit aliases make the intent discoverable.
    "campaign": {
        "confidence": 0.01,
        "threshold": 0.65,
        "base_pass_iou": 0.25,
        "gnms_mode": "projection",
    },
    # A deliberately smaller/faster configuration for interactive use.  It is
    # not a benchmark preset and must not be used for paper numbers.
    "fast": {
        "max_targets": 2,
        "target_select": "score",
    },
}
PRESETS["paper"] = dict(PRESETS["campaign_v3"])
PRESETS["reproduce_v3"] = dict(PRESETS["campaign_v3"])


def list_presets():
    """Return the available preset names."""
    return sorted(PRESETS)


def resolve_preset(name: str) -> Dict[str, Any]:
    """Return a copy of the named preset, raising an actionable error if unknown."""
    if name is None:
        return {}
    clean = str(name).strip().lower().replace("-", "_")
    if clean not in PRESETS:
        raise ConfigurationError(
            f"Unknown configuration preset {name!r}.",
            code="UNKNOWN_PRESET",
            details={"preset": name, "available": list_presets()},
            remediation=f"Choose one of: {', '.join(list_presets())}.",
        )
    return dict(PRESETS[clean])


def apply_preset(config: Mapping[str, Any], name: str) -> Dict[str, Any]:
    """Overlay ``name`` underneath an explicit configuration mapping."""
    merged = resolve_preset(name)
    merged.update(dict(config or {}))
    if name:
        merged.setdefault("preset", str(name))
    return merged


__all__ = ["PRESETS", "list_presets", "resolve_preset", "apply_preset"]
