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

"""Runtime knobs shared by every framework server (stdlib only).

YOLF_DATASET: Name of the label set a server must load.
YOLF_MAX_BATCH: Largest number of tiles handed to detector in one forward pass.
"""

import os

DATASET_ENV = "YOLF_DATASET"
MAX_BATCH_ENV = "YOLF_MAX_BATCH"
DEFAULT_MAX_BATCH = 16


def dataset_override():
    """The dataset name requested through YOLF_DATASET, or None."""
    value = os.environ.get(DATASET_ENV, "").strip()
    return value or None


def effective_dataset_files(config):
    """Label-set yaml files a server should load."""
    override = dataset_override()
    if override:
        name = override[:-5] if override.endswith(".yaml") else override
        return [f"{name}.yaml"]
    files = (config or {}).get("datasets") or []
    return list(files)


BYTES_PER_TILE_ESTIMATE = 160 * 1024 * 1024
AUTO_MAX_BATCH_CAP = 64
AUTO_MAX_BATCH_FLOOR = 4
_auto_batch_cache = {}


def _auto_max_batch():
    """Batch size derived from the free device memory (cached per process)."""
    if "value" in _auto_batch_cache:
        return _auto_batch_cache["value"]
    value = DEFAULT_MAX_BATCH
    try:
        import torch
        if torch.cuda.is_available():
            free_bytes, _total = torch.cuda.mem_get_info()
            value = int(free_bytes * 0.6 // BYTES_PER_TILE_ESTIMATE)
            value = max(AUTO_MAX_BATCH_FLOOR, min(AUTO_MAX_BATCH_CAP, value))
    except Exception:
        value = DEFAULT_MAX_BATCH
    _auto_batch_cache["value"] = value
    return value


def max_batch():
    """Tiles per detector forward pass."""
    raw = os.environ.get(MAX_BATCH_ENV, "").strip().lower()
    if not raw or raw == "auto":
        return _auto_max_batch()
    try:
        value = int(raw)
    except ValueError:
        value = DEFAULT_MAX_BATCH
    return max(1, value)


def chunked(seq, size):
    """Yield consecutive slices of seq with at most size items."""
    size = max(1, int(size))
    try:
        length = len(seq)
    except TypeError:
        seq = list(seq)
        length = len(seq)
    for i in range(0, length, size):
        yield seq[i:i + size]
