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

"""Canonical label mapping between dataset namespaces and the COCO namespace.

Different datasets and model output namespaces use different names for the
same object class (e.g. DOTA ``plane``/SODA ``aeroplane`` vs COCO
``airplane``; VisDrone ``motorbike`` vs COCO ``motorcycle``). Before any
GT/prediction matching, every label is mapped into one canonical COCO
namespace so classes actually align.
"""

# dataset-specific label -> canonical COCO label
CANONICAL_LABEL_MAP = {
    # SODA-A val export and DOTA-COCO GT export naming (COCO id 4)
    "aeroplane": "airplane",
    # DOTA-1.0 naming
    "plane": "airplane",
    "small-vehicle": "car",
    "large-vehicle": "truck",
    "ship": "boat",
    # VisDrone naming
    "motorbike": "motorcycle",
    # legacy single-letter label seen in some pipelines
    "p": "person",
}


def canonical_label(label):
    """Map one label into the canonical COCO namespace.

    Unknown labels pass through unchanged.
    """
    if label is None:
        return label
    key = str(label).strip().lower()
    return CANONICAL_LABEL_MAP.get(key, str(label))


def canonicalize(records):
    """Map every label in ``records`` to the canonical COCO namespace.

    Args:
        records: dict of ``{fname: [{"label": ..., "bbox": ..., "score": ...}, ...]}``
            or ``{fname: {"bounding_boxes": [...]}}`` (prediction wrapper).

    Returns:
        (mapped_records, rename_counts) where rename_counts maps
        old label -> number of objects renamed.
    """
    out = {}
    renames = {}
    for fname, value in records.items():
        if isinstance(value, dict) and "bounding_boxes" in value:
            boxes = value["bounding_boxes"]
            wrapper = True
        elif isinstance(value, list):
            boxes = value
            wrapper = False
        else:
            boxes = []
            wrapper = True

        new_boxes = []
        for box in boxes:
            new_box = dict(box)
            old = new_box.get("label")
            new = canonical_label(old)
            if new != old:
                renames[str(old)] = renames.get(str(old), 0) + 1
            new_box["label"] = new
            new_boxes.append(new_box)

        if wrapper:
            new_value = dict(value)
            new_value["bounding_boxes"] = new_boxes
            out[fname] = new_value
        else:
            out[fname] = new_boxes
    return out, renames
