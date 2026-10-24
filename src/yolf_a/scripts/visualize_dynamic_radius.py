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

def visualize_radius_data(file_path):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    records = []
    print(f"Reading {file_path}...")
    
    with open(file_path, 'r') as f:
        for line in f:
            try:
                data = json.loads(line)
                if 'tile_radius' in data and data['tile_radius']:
                    entry = {
                        'Min Radius': data['tile_radius']['min'],
                        'Max Radius': data['tile_radius']['max'],
                        'Mean Radius': data['tile_radius']['mean'],
                        'Tiles Count': sum(s.get('tiles_count', 0) for s in data.get('stage_metrics', {}).values()),
                        'Pipeline Core': data.get('pipeline_core', 0)
                    }
                    # Add Alpha metrics if available
                    if 'tile_alpha' in data and data['tile_alpha']:
                        entry['Min Alpha'] = data['tile_alpha']['min']
                        entry['Max Alpha'] = data['tile_alpha']['max']
                        entry['Mean Alpha'] = data['tile_alpha']['mean']
                    
                    records.append(entry)
            except:
                continue

    if not records:
        print("No valid metric data found.")
        return

    df = pd.DataFrame(records)

    # Setup the figure with three subplots
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(22, 6))
    sns.set_theme(style="whitegrid")

    # 1. Distribution of Tile Radii
    df_rad_melted = df.melt(value_vars=['Min Radius', 'Max Radius', 'Mean Radius'], 
                            var_name='Metric', value_name='Radius Value')
    sns.kdeplot(data=df_rad_melted, x='Radius Value', hue='Metric', fill=True, common_norm=False, palette="viridis", alpha=0.5, ax=ax1)
    ax1.set_title("Distribution of Adaptive Suppression Radii", fontsize=14)
    ax1.set_xlabel("Radius Value (\u03C1)", fontsize=12)
    ax1.set_xlim(0, 1)

    # 2. Distribution of Alpha (Crowd Density Multiplier)
    if 'Mean Alpha' in df.columns:
        df_alpha_melted = df.melt(value_vars=['Min Alpha', 'Max Alpha', 'Mean Alpha'], 
                                var_name='Metric', value_name='Alpha Value')
        sns.kdeplot(data=df_alpha_melted, x='Alpha Value', hue='Metric', fill=True, common_norm=False, palette="magma", alpha=0.5, ax=ax2)
        ax2.set_title("Distribution of Crowd-Aware Alpha (\u03B1)", fontsize=14)
        ax2.set_xlabel("Alpha Value", fontsize=12)
    else:
        ax2.text(0.5, 0.5, "Alpha Data Not Found", ha='center', va='center')

    # 3. Correlation: Alpha vs Tiles Count
    if 'Mean Alpha' in df.columns:
        sns.scatterplot(data=df, x='Mean Alpha', y='Tiles Count', alpha=0.4, color='darkred', ax=ax3)
        sns.regplot(data=df, x='Mean Alpha', y='Tiles Count', scatter=False, color='black', ax=ax3)
        ax3.set_title("Crowd Density (\u03B1) vs Patch Budget", fontsize=14)
        ax3.set_xlabel("Mean Alpha per Frame", fontsize=12)
        ax3.set_ylabel("Total Tiles Used", fontsize=12)

    plt.tight_layout()
    out_dir = os.path.dirname(os.path.abspath(file_path))
    output_path = os.path.join(out_dir, "dynamic_performance_analysis.png")
    plt.savefig(output_path, dpi=300)
    print(f"\nSuccess! Analysis saved to: {output_path}")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(base_dir)
    default_path = os.path.join(parent_dir, 'processing_metrics.jsonl')
    
    target_path = sys.argv[1] if len(sys.argv) > 1 else default_path
    visualize_radius_data(target_path)
