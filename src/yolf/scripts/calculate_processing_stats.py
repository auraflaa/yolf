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

import os
import sys
import json
import statistics

def calculate_stats(file_path):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        sys.exit(1)

    # Initialize data structures for tracking multiple categories
    metrics = {
        'total_endpoint_time': [],
        'pipeline_core': [],
        'image_decode': [],
        'image_masking': [],
        'base_pass': [],
        'patch_inference': [],
        'patch_merging': [],
        'tiles_count': [],
        'inf_per_tile': [],
        'merge_per_tile': [],
        'tile_radius': [],
        'tile_alpha': [],
        'suppressed_centrality_mean': [],
        'suppressed_centrality_count': [],
    }

    total_records = 0
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
                
            try:
                data = json.loads(line)
                
                # Extract Global total
                if 'total_endpoint_time' in data:
                    metrics['total_endpoint_time'].append(float(data['total_endpoint_time']))
                if 'pipeline_core' in data:
                    metrics['pipeline_core'].append(float(data['pipeline_core']))
                
                # Walk through child dataset stages
                stage_metrics = data.get('stage_metrics', {})
                for dataset_info, stages in stage_metrics.items():
                    for stage_key in ['image_decode', 'image_masking', 'base_pass', 'patch_inference', 'patch_merging', 'tiles_count']:
                        if stage_key in stages:
                            metrics[stage_key].append(float(stages[stage_key]))

                    # Tile radius list — average per-call
                    rad_list = stages.get('tile_radius_list', [])
                    if rad_list:
                        metrics['tile_radius'].append(float(sum(rad_list) / len(rad_list)))

                    # Tile alpha list — average per-call
                    alpha_list = stages.get('tile_alpha_list', [])
                    if alpha_list:
                        metrics['tile_alpha'].append(float(sum(alpha_list) / len(alpha_list)))

                    # Suppressed centrality list — mean & count per-call
                    sc_list = stages.get('suppressed_centrality_list', [])
                    if sc_list:
                        metrics['suppressed_centrality_mean'].append(float(sum(sc_list) / len(sc_list)))
                        metrics['suppressed_centrality_count'].append(float(len(sc_list)))
                    else:
                        # Record zero suppressions for frames with no suppression
                        metrics['suppressed_centrality_count'].append(0.0)

                    if 'tiles_count' in stages and float(stages['tiles_count']) > 0:
                        count = float(stages['tiles_count'])
                        if 'patch_inference' in stages:
                            metrics['inf_per_tile'].append(float(stages['patch_inference']) / count)
                        if 'patch_merging' in stages:
                            metrics['merge_per_tile'].append(float(stages['patch_merging']) / count)
                            
                total_records += 1
            except (json.JSONDecodeError, ValueError):
                continue

    if total_records == 0:
        print("No valid JSON metric data in file.")
        sys.exit(0)

    # Output formatted blocks
    print(f"==================================================")
    print(f"   YOLF Processing Time Stats ({total_records} Total API Calls)   ")
    print(f"==================================================")
    
    stages_order = [
         ('Total Global API', 'total_endpoint_time'),
         ('Internal Pipe', 'pipeline_core'),
         ('Img Decode', 'image_decode'),
         ('Masking', 'image_masking'),
         ('Base Pass', 'base_pass'),
         ('Patch Inf', 'patch_inference'),
         ('Merging', 'patch_merging'),
         ('Tiles', 'tiles_count'),
         ('Inf /Tile', 'inf_per_tile'),
         ('Merge /Tile', 'merge_per_tile'),
         ('Tile Radius', 'tile_radius'),
         ('Tile Alpha', 'tile_alpha'),
         ('Supp Cent', 'suppressed_centrality_mean'),
         ('Supp Cnt', 'suppressed_centrality_count'),
    ]

    # Pre-calculate all stats
    calculated_stats = {}
    for title, key in stages_order:
        times = metrics[key]
        if not times:
            calculated_stats[key] = None
        else:
            count = len(times)
            stats = {
                'count': count,
                'mean': statistics.mean(times),
                'median': statistics.median(times),
                'min': min(times),
                'max': max(times),
            }
            try:
                stats['p90'] = statistics.quantiles(times, n=10)[8] if count >= 10 else None
                stats['p95'] = statistics.quantiles(times, n=20)[18] if count >= 20 else None
            except Exception:
                stats['p90'] = None
                stats['p95'] = None
            calculated_stats[key] = stats

    stages_order_compact = [
         ('Global API', 'total_endpoint_time'),
         ('Pipe Core', 'pipeline_core'),
         ('Masking', 'image_masking'),
         ('Base', 'base_pass'),
         ('Patch', 'patch_inference'),
         ('Merge', 'patch_merging'),
         ('Tiles', 'tiles_count'),
         ('Inf/T', 'inf_per_tile'),
         ('Merge/T', 'merge_per_tile'),
         ('Tile Rad', 'tile_radius'),
         ('Tile Alpha', 'tile_alpha'),
         ('Supp Cent', 'suppressed_centrality_mean'),
         ('Supp Cnt', 'suppressed_centrality_count'),
    ]

    headers = ["Metric"] + [title for title, _ in stages_order_compact]
    
    rows = []
    def get_row(metric_name, dict_key):
        row = [metric_name]
        for _, key in stages_order_compact:
            stats = calculated_stats.get(key)
            if stats is None or stats.get(dict_key) is None:
                row.append("N/A")
            else:
                if key in ('tiles_count', 'suppressed_centrality_count'):
                    row.append(f"{stats[dict_key]:.1f}")
                elif key in ('tile_radius', 'tile_alpha', 'suppressed_centrality_mean'):
                    row.append(f"{stats[dict_key]:.4f}")
                else:
                    row.append(f"{stats[dict_key]:.4f}s")
        return row

    rows.append(get_row("Mean", "mean"))
    rows.append(get_row("Median", "median"))
    rows.append(get_row("Min", "min"))
    rows.append(get_row("Max", "max"))
    rows.append(get_row("90th", "p90"))
    rows.append(get_row("95th", "p95"))

    print()
    # Draw top border
    print("┌" + "┬".join(["─"*12 for _ in headers]) + "┐")
    # Draw headers
    print("│" + "│".join([f"{h:^12}" for h in headers]) + "│")
    # Draw separator line
    print("├" + "┼".join(["─"*12 for _ in headers]) + "┤")
    # Draw rows
    for r in rows:
        print("│" + "│".join([f"{str(v):^12}" for v in r]) + "│")
    # Draw bottom border
    print("└" + "┴".join(["─"*12 for _ in headers]) + "┘")

    # ANSI Codes for the Bar Chart
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    GREY = '\033[90m'
    RESET = '\033[0m'
    BLUE = '\033[94m'

    # Print graphical bar chart securely
    if calculated_stats.get('pipeline_core') and calculated_stats['pipeline_core'].get('mean'):
        print(f"\n>>> Pipeline End-to-End Latency Breakdown Visual <<<")
        total = calculated_stats['pipeline_core']['mean']
        
        blocks = {
            'Mask': ('image_masking', GREEN),
            'Base': ('base_pass', YELLOW),
            'Patch': ('patch_inference', RED),
            'Merge': ('patch_merging', BLUE)
        }
        
        bar_len = 65
        bar = ""
        legend = ""
        used_p = 0
        for name, (key, color) in blocks.items():
            if calculated_stats[key] and calculated_stats[key].get('mean'):
                val = calculated_stats[key]['mean']
                percentage = val / total
                chars = int(percentage * bar_len)
                used_p += chars
                bar += color + ("█" * chars) + RESET
                legend += f"{color}■ {name} ({int(percentage*100)}%){RESET}   "
        
        rem = max(0, bar_len - used_p)
        bar += GREY + ("█" * rem) + RESET
        legend += f"{GREY}■ Minor ({int((rem/bar_len)*100)}%){RESET}"
        
        print(f"\n[{bar}]\n{legend}\n")

    # Suppressed Centrality NMS Quality Summary
    sc_mean_stats = calculated_stats.get('suppressed_centrality_mean')
    sc_cnt_stats  = calculated_stats.get('suppressed_centrality_count')
    print(">>> Centrality-Based NMS Quality <<<")
    if sc_mean_stats:
        mean_c = sc_mean_stats['mean']

        # Visual scale: 0.0 (image center) -> 1.0 (image edge)
        # Zones: [0.0-0.3] Critical | [0.3-0.5] Caution | [0.5-0.7] Acceptable | [0.7-1.0] Ideal
        scale_len = 40
        pos = int(mean_c * scale_len)
        pos = max(0, min(scale_len - 1, pos))
        zone_colors = [
            (int(0.3 * scale_len), RED,    'Critical'),
            (int(0.5 * scale_len), YELLOW, 'Caution'),
            (int(0.7 * scale_len), GREEN,  'Acceptable'),
            (scale_len,            BLUE,   'Ideal'),
        ]
        scale_bar = ''
        for i in range(scale_len):
            ch = chr(0x25B2) if i == pos else chr(0x2500)
            color = RESET
            for threshold, col, _ in zone_colors:
                if i < threshold:
                    color = col
                    break
            scale_bar += color + ch + RESET

        # Zone label for the current value
        zone_label = 'Ideal'
        zone_color = BLUE
        for threshold, col, label in zone_colors:
            if pos < threshold:
                zone_label = label
                zone_color = col
                break

        print(f"  Suppression Quality Scale (0=Center -> 1=Edge)")
        print(f"  [{scale_bar}]")
        print(f"  {RED}\u25a0 Critical{RESET}  {YELLOW}\u25a0 Caution{RESET}  {GREEN}\u25a0 Acceptable{RESET}  {BLUE}\u25a0 Ideal{RESET}")
        print(f"  Mean : {mean_c:.4f}  ->  {zone_color}{zone_label}{RESET}")
        print(f"  Median                     : {sc_mean_stats['median']:.4f}")
        print(f"  Min / Max                  : {sc_mean_stats['min']:.4f} / {sc_mean_stats['max']:.4f}")
    else:
        print("  No suppressed centrality data recorded yet.")
    if sc_cnt_stats:
        print(f"  Avg suppressions/frame     : {sc_cnt_stats['mean']:.1f}")
    print()

if __name__ == "__main__":
    # Update: Look in current dir, then parent dir for the log file
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(base_dir)
    
    if len(sys.argv) > 1:
        file_path = os.path.abspath(sys.argv[1])
    else:
        # Default choices
        candidates = [
            os.path.join(base_dir, 'processing_metrics.jsonl'),
            os.path.join(parent_dir, 'processing_metrics.jsonl')
        ]
        file_path = candidates[0]
        for c in candidates:
            if os.path.exists(c):
                file_path = c
                break
        
    calculate_stats(file_path)
