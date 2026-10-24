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

"""
Centrality NMS Analysis Script
================================
Reads processing_metrics.jsonl and produces a 4-panel analysis of:

  1. Suppressed Centrality Distribution  — histogram + KDE of the geometric
     trust scores of every detection that was DELETED by NMS. A healthy
     pipeline should show a left-skewed distribution (low centrality = edge
     detections correctly discarded).

  2. Suppression Rate Over Time          — rolling mean of how many boxes
     are discarded per frame, useful for spotting busy vs quiet scenes.

  3. Mean Suppressed Centrality vs Tiles — scatter plot correlating per-frame
     mean suppressed centrality with the number of tiles processed.  High
     tile counts with low suppressed centrality = the tiling is working well.

  4. NMS Functioning Verdict             — stacked bar per confidence bin
     showing how many suppressions came from normal patches (centrality ≤ 1.0)
     vs Jumbo base-pass overrides (centrality = 1.1).

Usage:
    python3 analyze_centrality.py [path/to/processing_metrics.jsonl]
"""

import json
import os
import sys
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── helpers ──────────────────────────────────────────────────────────────────

def load_metrics(file_path):
    """Parse the JSONL file and return structured data."""
    records = []
    flat_centralities = []     # all suppressed centralities across frames
    flat_jumbo = []            # 1.1-tagged (jumbo) suppressions

    with open(file_path, 'r') as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                sc_stats = data.get('suppressed_centrality', {})

                row = {
                    'total_time':   data.get('total_endpoint_time', None),
                    'pipeline_core': data.get('pipeline_core', None),
                    'tiles_count':  sum(
                        s.get('tiles_count', 0)
                        for s in data.get('stage_metrics', {}).values()
                    ),
                    'sc_mean':   sc_stats.get('mean', None),
                    'sc_min':    sc_stats.get('min',  None),
                    'sc_max':    sc_stats.get('max',  None),
                    'sc_count':  sc_stats.get('count', 0),
                }
                records.append(row)

                # Collect individual values from stage_metrics
                for ds in data.get('stage_metrics', {}).values():
                    vals = ds.get('suppressed_centrality_list', [])
                    for v in vals:
                        if v > 1.0:
                            flat_jumbo.append(v)
                        else:
                            flat_centralities.append(v)
            except Exception:
                continue

    df = pd.DataFrame(records)
    return df, flat_centralities, flat_jumbo


def print_summary(df, flat_c, flat_j):
    total_suppressed = len(flat_c) + len(flat_j)
    print("\n" + "="*55)
    print("   Centrality NMS Analysis — Summary")
    print("="*55)
    print(f"  Frames analysed         : {len(df)}")
    print(f"  Total suppressions      : {total_suppressed}")
    print(f"    Normal (edge) patches : {len(flat_c)}")
    print(f"    Jumbo base-pass wins  : {len(flat_j)}")
    if flat_c:
        arr = np.array(flat_c)
        print(f"  Normal suppressed centrality:")
        print(f"    Mean  : {arr.mean():.4f}")
        print(f"    Median: {np.median(arr):.4f}")
        print(f"    Std   : {arr.std():.4f}")
        pct_low = (arr < 0.5).mean() * 100
        print(f"    % < 0.5 (edge suppressions): {pct_low:.1f}%  ", end="")
        print("✓ NMS is working well" if pct_low >= 50 else "⚠ Review NMS threshold")
    print("="*55 + "\n")


# ── main visualisation ────────────────────────────────────────────────────────

def analyse(file_path):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    print(f"Reading {file_path}...")
    df, flat_c, flat_j = load_metrics(file_path)

    if df.empty:
        print("No records found.")
        return

    print_summary(df, flat_c, flat_j)

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(22, 12))
    fig.suptitle("Centrality-Based NMS — Quality Analysis", fontsize=18, fontweight='bold', y=1.01)
    ax1, ax2, ax3, ax4 = axes.flatten()

    # ── Panel 1: Suppressed Centrality Distribution ──────────────────────────
    if flat_c:
        arr = np.array(flat_c)
        sns.histplot(arr, bins=30, kde=True, color='steelblue', alpha=0.65, ax=ax1)
        ax1.axvline(arr.mean(),   color='red',    linestyle='--', lw=1.8, label=f'Mean: {arr.mean():.3f}')
        ax1.axvline(np.median(arr), color='orange', linestyle=':',  lw=1.8, label=f'Median: {np.median(arr):.3f}')
        ax1.axvspan(0, 0.5, alpha=0.07, color='red',   label='Edge zone (<0.5)')
        ax1.axvspan(0.5, 1, alpha=0.07, color='green', label='Centre zone (≥0.5)')
        ax1.set_title("Suppressed Detection Centrality\n(lower = edge detections correctly removed)", fontsize=13)
        ax1.set_xlabel("Centrality Score  [0 = tile edge · 1 = tile centre]", fontsize=11)
        ax1.set_ylabel("Count", fontsize=11)
        ax1.set_xlim(0, 1)
        ax1.legend(fontsize=10)
    else:
        ax1.text(0.5, 0.5, "No suppression data yet", ha='center', va='center', fontsize=13)
        ax1.set_title("Suppressed Detection Centrality", fontsize=13)

    # ── Panel 2: Suppression Count Over Time (rolling) ───────────────────────
    sc_counts = df['sc_count'].fillna(0).astype(int)
    ax2.bar(range(len(sc_counts)), sc_counts, color='slategrey', alpha=0.45, label='Per-frame suppressions')
    if len(sc_counts) >= 5:
        rolling = sc_counts.rolling(5, min_periods=1).mean()
        ax2.plot(rolling.values, color='crimson', lw=2, label='Rolling mean (5)')
    ax2.set_title("NMS Suppressions Per Frame", fontsize=13)
    ax2.set_xlabel("Frame index", fontsize=11)
    ax2.set_ylabel("Suppressed boxes", fontsize=11)
    ax2.legend(fontsize=10)

    # ── Panel 3: Mean Suppressed Centrality vs Tiles Count ───────────────────
    valid = df.dropna(subset=['sc_mean', 'tiles_count'])
    if not valid.empty:
        sns.scatterplot(data=valid, x='tiles_count', y='sc_mean',
                        alpha=0.55, color='mediumorchid', s=60, ax=ax3)
        if len(valid) >= 3:
            sns.regplot(data=valid, x='tiles_count', y='sc_mean',
                        scatter=False, color='black', line_kws={'lw': 1.5}, ax=ax3)
        ax3.axhline(0.5, color='red', linestyle='--', lw=1.2, label='Centrality = 0.5')
        ax3.set_title("Mean Suppressed Centrality vs Tiles Used\n(low = NMS correctly deleting edge detections)", fontsize=13)
        ax3.set_xlabel("Total Tiles Per Frame", fontsize=11)
        ax3.set_ylabel("Mean Suppressed Centrality", fontsize=11)
        ax3.set_ylim(0, 1.05)
        ax3.legend(fontsize=10)
    else:
        ax3.text(0.5, 0.5, "Insufficient data", ha='center', va='center', fontsize=13)

    # ── Panel 4: Normal vs Jumbo Suppressions (stacked bar) ──────────────────
    normal_count = len(flat_c)
    jumbo_count  = len(flat_j)
    total        = normal_count + jumbo_count

    if total > 0:
        labels   = ['All Suppressions']
        normals  = [normal_count]
        jumbos   = [jumbo_count]
        bars_n = ax4.bar(labels, normals, color='steelblue',   label=f'Edge patches ({normal_count})')
        bars_j = ax4.bar(labels, jumbos,  bottom=normals,
                         color='darkorange', label=f'Jumbo base-pass overrides ({jumbo_count})')

        # Percentage annotations
        ax4.text(0, normal_count / 2,  f"{normal_count/total*100:.1f}%",
                 ha='center', va='center', color='white', fontweight='bold', fontsize=14)
        if jumbo_count:
            ax4.text(0, normal_count + jumbo_count / 2, f"{jumbo_count/total*100:.1f}%",
                     ha='center', va='center', color='white', fontweight='bold', fontsize=14)

        ax4.set_title("NMS Suppression Type Breakdown\n(Jumbo = base-pass centrality 1.1 override)", fontsize=13)
        ax4.set_ylabel("Total suppressed detections", fontsize=11)
        ax4.legend(fontsize=11)
        ax4.set_ylim(0, total * 1.2)
    else:
        ax4.text(0.5, 0.5, "No suppressions recorded", ha='center', va='center', fontsize=13)
        ax4.set_title("Suppression Type Breakdown", fontsize=13)

    plt.tight_layout()
    out_dir = os.path.dirname(os.path.abspath(file_path))
    output_path = os.path.join(out_dir, "centrality_analysis.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}\n")


if __name__ == "__main__":
    base_dir    = os.path.dirname(os.path.abspath(__file__))
    parent_dir  = os.path.dirname(base_dir)
    default_path = os.path.join(parent_dir, 'processing_metrics.jsonl')
    target_path  = sys.argv[1] if len(sys.argv) > 1 else default_path
    analyse(target_path)
