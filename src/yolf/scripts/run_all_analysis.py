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
run_all_analysis.py
===================
Master runner: auto-discovers every processing_metrics.jsonl file in both
pipeline roots (Yolf_Semi-Dynamic and Yolf_Dynamic) and their sub-directories,
then runs all four analysis scripts against each file.

Output PNGs are saved NEXT TO the metrics file that was analysed, so each
sub-folder gets its own set of charts.

Usage:
    # Run on all discovered files (default):
    python3 run_all_analysis.py

    # Run on a specific file only:
    python3 run_all_analysis.py /path/to/processing_metrics.jsonl

    # Run on a specific pipeline root:
    python3 run_all_analysis.py /path/to/Yolf_Semi-Dynamic
"""

import os
import sys
import importlib.util

# ── locate script directory and load sibling scripts ─────────────────────────
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
CURRENT_PIPELINE_ROOT = os.path.dirname(SCRIPTS_DIR)
SRC_DIR = os.path.dirname(CURRENT_PIPELINE_ROOT)
REPO_ROOT = os.path.dirname(SRC_DIR)


def load_module(script_name):
    path = os.path.join(SCRIPTS_DIR, script_name)
    spec = importlib.util.spec_from_file_location(script_name[:-3], path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── discovery ─────────────────────────────────────────────────────────────────

# Roots to search if no path is provided
DEFAULT_SEARCH_ROOTS = [CURRENT_PIPELINE_ROOT]

# Repo-wide roots for --all mode
ALL_PIPELINE_ROOTS = [
    os.path.join(SRC_DIR, "yolf"),
    os.path.join(SRC_DIR, "yolf_a"),
    os.path.join(SRC_DIR, "yolf_s"),
]

def discover_metric_files(roots, recursive=False):
    """Walk pipeline roots and collect processing_metrics.jsonl paths."""
    found = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        
        if recursive:
            for dirpath, _, filenames in os.walk(root):
                if "processing_metrics.jsonl" in filenames:
                    found.append(os.path.join(dirpath, "processing_metrics.jsonl"))
        else:
            root_file = os.path.join(root, "processing_metrics.jsonl")
            if os.path.isfile(root_file):
                found.append(root_file)
    return sorted(list(set(found)))


# ── runners ───────────────────────────────────────────────────────────────────

def run_all_on_file(metrics_path, modules):
    print("\n" + "=" * 65)
    print(f"  Analysing: {metrics_path}")
    print("=" * 65)

    label = os.path.relpath(
        os.path.dirname(metrics_path),
        REPO_ROOT
    )

    # 1. Stats table (text only, no figure)
    if not modules.get('no_table', False):
        print(f"\n{'-'*30} Processing Stats {'-'*30}")
        try:
            modules['stats'].calculate_stats(metrics_path)
        except Exception as e:
            print(f"  [calculate_processing_stats] ERROR: {e}")

    # 2. Dynamic radius / alpha viz
    print(f"\n{'-'*30} Radius + Alpha Viz {'-'*30}")
    try:
        import matplotlib
        matplotlib.use('Agg')          # headless
        import matplotlib.pyplot as plt
        modules['radius'].visualize_radius_data(metrics_path)
        plt.close('all')
    except Exception as e:
        print(f"  [visualize_dynamic_radius] ERROR: {e}")

    # 3. Latency scaling
    print(f"\n{'-'*30} Latency Scaling {'-'*30}")
    try:
        import matplotlib.pyplot as plt
        modules['latency'].analyze_latency_scaling(metrics_path)
        plt.close('all')
    except Exception as e:
        print(f"  [analyze_latency_scaling] ERROR: {e}")

    # 4. Centrality analysis
    print(f"\n{'-'*30} Centrality NMS Analysis {'-'*30}")
    try:
        import matplotlib.pyplot as plt
        modules['centrality'].analyse(metrics_path)
        plt.close('all')
    except Exception as e:
        print(f"  [analyze_centrality] ERROR: {e}")

    print(f"\n  [OK] Done -> {label}/")


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if "--help" in sys.argv or "-h" in sys.argv:
        print("Usage: python run_all_analysis.py [path/to/metrics.jsonl] [--all] [--recursive] [--no-table]")
        sys.exit(0)

    import matplotlib
    matplotlib.use('Agg')   # must be set before any plt import

    # Load all analysis modules once
    modules = {
        'stats':      load_module('calculate_processing_stats.py'),
        'radius':     load_module('visualize_dynamic_radius.py'),
        'latency':    load_module('analyze_latency_scaling.py'),
        'centrality': load_module('analyze_centrality.py'),
        'no_table':   "--no-table" in sys.argv
    }

    # Determine target files
    search_all = "--all" in sys.argv
    recursive  = "--recursive" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    
    if args:
        arg = os.path.abspath(args[0])
        if os.path.isfile(arg):
            targets = [arg]
        elif os.path.isdir(arg):
            targets = discover_metric_files([arg], recursive=True) # Explicit dir is always recursive
        else:
            print(f"Path not found: {arg}")
            sys.exit(1)
    else:
        roots = ALL_PIPELINE_ROOTS if search_all else DEFAULT_SEARCH_ROOTS
        targets = discover_metric_files(roots, recursive=recursive)

    if not targets:
        print("No processing_metrics.jsonl files found.")
        print(f"Search roots: {roots}")
        print("Tip: Use --recursive to search sub-directories.")
        sys.exit(0)

    print(f"\nFound {len(targets)} metric file(s) to analyze.")
    if search_all:
        print("Mode: --all (searching all pipelines)")
    
    if recursive:
        print("Mode: Recursive (searching sub-directories)")
    else:
        print(f"Mode: Local Root (searching {os.path.basename(CURRENT_PIPELINE_ROOT)} root only)")
        print("Tip: Use --recursive for deep search.")

    for t in targets:
        print(f"  * {os.path.relpath(t, REPO_ROOT)}")

    for path in targets:
        run_all_on_file(path, modules)

    print("\n" + "=" * 65)
    print(f"  Batch complete. {len(targets)} file(s) processed.")
    print("=" * 65 + "\n")
