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
YOLF_EMPTY_CACHE_INTERVAL: Release unused CUDA blocks every N images (0 disables).
"""

import os
from itertools import count

DATASET_ENV = "YOLF_DATASET"
MAX_BATCH_ENV = "YOLF_MAX_BATCH"
EMPTY_CACHE_ENV = "YOLF_EMPTY_CACHE_INTERVAL"
DEFAULT_MAX_BATCH = 16
DEFAULT_EMPTY_CACHE_INTERVAL = 100
_empty_cache_calls = count(1)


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


def empty_cache_interval():
    """Number of images between CUDA cache releases (0 disables)."""
    raw = os.environ.get(EMPTY_CACHE_ENV, "").strip()
    if not raw:
        return DEFAULT_EMPTY_CACHE_INTERVAL
    try:
        return max(0, int(raw))
    except ValueError:
        return DEFAULT_EMPTY_CACHE_INTERVAL


def reset_empty_cache_counter():
    """Reset the process-local call counter (used by tests)."""
    global _empty_cache_calls
    _empty_cache_calls = count(1)


def maybe_empty_cuda_cache():
    """Release unused CUDA blocks at most once every N calls.

    ``torch.cuda.empty_cache()`` is a synchronizing allocator operation and is
    intentionally not run after every image.  The caching allocator reuses
    blocks across images; a periodic release keeps long live-server runs from
    accumulating reserved memory without paying the cost on every request.
    Set ``YOLF_EMPTY_CACHE_INTERVAL=1`` for the historical per-image behaviour,
    or ``0`` to disable releases entirely.
    """
    interval = empty_cache_interval()
    if interval <= 0:
        return False
    try:
        import torch
        if not torch.cuda.is_available():
            return False
    except Exception:
        return False
    if next(_empty_cache_calls) % interval != 0:
        return False
    torch.cuda.empty_cache()
    return True
