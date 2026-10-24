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

import json
import os
import sys
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

def visualize_tile_efficiency(output_dir):
    if not os.path.exists(output_dir):
        print(f"Output directory not found: {output_dir}")
        return

    # Data collection for DataFrame
    records = []
    
    json_files = list(Path(output_dir).glob("*.json"))
    print(f"Found {len(json_files)} result files. Generating Violin Plot...")

    for file_path in json_files:
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            total_objs = len(data.get('bounding_boxes', []))
            stage_metrics = data.get('stage_metrics', {})
            
            tile_count = None
            for key, val in stage_metrics.items():
                if isinstance(val, dict) and 'tiles_count' in val:
                    tile_count = val['tiles_count']
                    break
            
            if tile_count is not None:
                records.append({
                    'Tiles Triggered': int(tile_count),
                    'Objects Detected': int(total_objs)
                })
        except:
            continue

    if not records:
        print("No valid data found in results.")
        return

    df = pd.DataFrame(records)

    # --- Plotting with Seaborn ---
    plt.figure(figsize=(10, 6))
    
    sns.set_theme(style="whitegrid")
    # Using palette="viridis" but without grouping by hue manually to avoid deprecation warnings if not needed
    sns.violinplot(x='Tiles Triggered', y='Objects Detected', data=df, 
                   hue='Tiles Triggered', palette="viridis", inner="quartile", legend=False)

    plt.title("YOLF Efficiency: Objects vs Patch Budget", fontsize=14)
    plt.xlabel("Tiles (Patches) Used", fontsize=12)
    plt.ylabel("Objects Detected", fontsize=12)
    plt.ylim(bottom=0)

    plt.tight_layout()
    # Save in current directory
    output_path = "yolf_output_analysis.png"
    plt.savefig(output_path)
    print(f"Success! Violin analysis saved to: {os.path.abspath(output_path)}")

if __name__ == "__main__":
    # Update: Adjusted default path to point to the pipeline directory
    default_dir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    
    if len(sys.argv) > 1:
        target_dir = sys.argv[1]
    else:
        target_dir = default_dir
        
    visualize_tile_efficiency(target_dir)
