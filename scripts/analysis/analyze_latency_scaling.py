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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def analyze_latency_scaling(file_path):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    records = []
    print(f"Analyzing latency scaling in {file_path}...")

    with open(file_path) as f:
        for line in f:
            try:
                data = json.loads(line)
                total_tiles = sum(s.get('tiles_count', 0) for s in data.get('stage_metrics', {}).values())
                if total_tiles > 0:
                    records.append({
                        'Tiles Count': int(total_tiles),
                        'Pipeline Core (s)': data.get('pipeline_core', 0),
                        'Inference Time (s)': sum(s.get('patch_inference', 0) for s in data.get('stage_metrics', {}).values()),
                        'Base Pass (s)': sum(s.get('base_pass', 0) for s in data.get('stage_metrics', {}).values())
                    })
            except (OSError, TypeError, ValueError, KeyError):
                continue

    if not records:
        print("No valid data found.")
        return

    df = pd.DataFrame(records)

    # Calculate average time per tile count
    avg_per_count = df.groupby('Tiles Count')['Pipeline Core (s)'].mean().reset_index()

    plt.figure(figsize=(12, 7))
    sns.set_theme(style="whitegrid")

    # Boxplot to show distribution per tile count
    sns.boxplot(data=df, x='Tiles Count', y='Pipeline Core (s)', hue='Tiles Count', palette="rocket", legend=False)

    # Line plot to show the trend
    plt.plot(range(len(avg_per_count)), avg_per_count['Pipeline Core (s)'], marker='o', color='black', linewidth=2, label='Mean Latency')

    # Calculate linear regression to find "Cost per extra tile"
    if len(avg_per_count) > 1:
        z = np.polyfit(df['Tiles Count'], df['Pipeline Core (s)'], 1)
        cost_per_tile = z[0] * 1000  # ms
        plt.title(f"Latency Scaling: Pipeline Core vs Tile Count\n(Estimated Cost: {cost_per_tile:.2f}ms per extra tile)", fontsize=14)
    else:
        plt.title("Latency Scaling: Pipeline Core vs Tile Count", fontsize=14)

    plt.xlabel("Total Tiles Processed (Base + Layer 1 + Layer 2)", fontsize=12)
    plt.ylabel("Core Pipeline Latency (Seconds)", fontsize=12)
    plt.legend()

    plt.tight_layout()
    out_dir = os.path.dirname(os.path.abspath(file_path))
    output_path = os.path.join(out_dir, "latency_scaling_analysis.png")
    plt.savefig(output_path, dpi=300)
    print(f"\nSuccess! Latency analysis saved to: {output_path}")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(base_dir)
    default_path = os.path.join(parent_dir, 'processing_metrics.jsonl')

    target_path = sys.argv[1] if len(sys.argv) > 1 else default_path
    analyze_latency_scaling(target_path)
