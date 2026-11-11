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

"""Regression tests for legacy patch-prediction fusion."""

import unittest
from unittest.mock import patch

from yolf import utils


def frame(frame_id, x, y, box, score, centrality):
    return {
        "frame_id": frame_id,
        "frame_pos": (x, y, 100, 100),
        "bounding_boxes": [
            {
                "bbox": box,
                "label": "person",
                "score": score,
                "centrality": centrality,
            }
        ],
    }


class LegacyFusionSortingTests(unittest.TestCase):
    def test_final_nms_honors_sort_by_centrality(self):
        boxes = [
            frame(0, 0, 0, [10, 10, 30, 30], 0.9, 0.2),
            frame(1, 10, 0, [20, 10, 30, 30], 0.8, 0.9),
        ]
        calls = []
        original = utils.nms

        def recording_nms(dets, thresh, sort_by_centrality=False):
            calls.append(sort_by_centrality)
            return original(dets, thresh, sort_by_centrality=sort_by_centrality)

        with patch.object(utils, "nms", side_effect=recording_nms):
            merged, _ = utils.merge_patch_predictions(
                boxes,
                "person",
                image=None,
                global_nms_threshold=0.4,
                sort_by_centrality=True,
            )

        self.assertEqual(len(merged), 1)
        self.assertEqual(calls, [True])


if __name__ == "__main__":
    unittest.main()
