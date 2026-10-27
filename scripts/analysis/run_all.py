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
run_all.py
==========
Master runner for the YOLF processing-metric utilities. It discovers every
``processing_metrics.jsonl`` file in a directory tree and runs the statistics,
dynamic-radius, latency-scaling, and centrality analyses against each file.

Charts and tables are written NEXT TO the metrics file that was analysed, so
each experiment folder keeps its own reports.

Usage:
    # Run on the current directory (non-recursive):
    python scripts/analysis/run_all.py

    # Run on a specific metrics file:
    python scripts/analysis/run_all.py /path/to/processing_metrics.jsonl

    # Recursively scan the current directory or a specific root:
    python scripts/analysis/run_all.py --recursive
    python scripts/analysis/run_all.py /path/to/results --recursive

    # Recursively scan the whole repository (skips ref/, weights/, and caches):
    python scripts/analysis/run_all.py --all
"""

import importlib.util
import os
import sys

# ── locate the repository root and load sibling scripts ──────────────────────
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPTS_DIR))

# Directories that never contain experiment results worth scanning.
EXCLUDED_DIRS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "ci-artifacts",
    "dist",
    "node_modules",
    "ref",
    "site",
    "tmp",
    "weights",
}


def require_analysis_dependencies():
    """Exit with an actionable message when plotting libraries are missing."""
    missing = [
        name
        for name in ("matplotlib", "pandas", "seaborn")
        if importlib.util.find_spec(name) is None
    ]
    if missing:
        print(f"Missing analysis dependencies: {', '.join(missing)}")
        print("Install them with: python -m pip install matplotlib pandas seaborn")
        sys.exit(1)


def load_module(script_name):
    path = os.path.join(SCRIPTS_DIR, script_name)
    spec = importlib.util.spec_from_file_location(script_name[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── discovery ─────────────────────────────────────────────────────────────────

# Root to search if no path is provided.
DEFAULT_SEARCH_ROOTS = [os.getcwd()]


def discover_metric_files(roots, recursive=False):
    """Walk roots and collect ``processing_metrics.jsonl`` paths."""
    found = []
    for root in roots:
        if not os.path.isdir(root):
            continue

        if recursive:
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = sorted(
                    name
                    for name in dirnames
                    if name not in EXCLUDED_DIRS and not name.startswith(".")
                )
                if "processing_metrics.jsonl" in filenames:
                    found.append(os.path.join(dirpath, "processing_metrics.jsonl"))
        else:
            root_file = os.path.join(root, "processing_metrics.jsonl")
            if os.path.isfile(root_file):
                found.append(root_file)
    return sorted(set(found))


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
            print(f"  [compute_processing_stats] ERROR: {e}")

    # 2. Dynamic radius / alpha viz
    print(f"\n{'-'*30} Radius + Alpha Viz {'-'*30}")
    try:
        import matplotlib
        matplotlib.use('Agg')          # headless
        import matplotlib.pyplot as plt
        modules['radius'].visualize_radius_data(metrics_path)
        plt.close('all')
    except Exception as e:
        print(f"  [plot_dynamic_radius] ERROR: {e}")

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
        print(
            "Usage: python scripts/analysis/run_all.py "
            "[path/to/metrics.jsonl] [--all] [--recursive] [--no-table]"
        )
        sys.exit(0)

    # Determine target files.
    search_all = "--all" in sys.argv
    recursive = "--recursive" in sys.argv
    args = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    roots = [REPO_ROOT] if search_all else DEFAULT_SEARCH_ROOTS

    if args:
        arg = os.path.abspath(args[0])
        if os.path.isfile(arg):
            targets = [arg]
        elif os.path.isdir(arg):
            roots = [arg]
            targets = discover_metric_files(roots, recursive=True)
        else:
            print(f"Path not found: {arg}")
            sys.exit(1)
    else:
        targets = discover_metric_files(roots, recursive=search_all or recursive)

    if not targets:
        print("No processing_metrics.jsonl files found.")
        print(f"Search roots: {', '.join(roots)}")
        print("Tip: Use --recursive to search sub-directories.")
        sys.exit(0)

    require_analysis_dependencies()

    import matplotlib
    matplotlib.use("Agg")  # must be set before any plt import

    # Load all analysis modules once.
    modules = {
        "stats": load_module("compute_processing_stats.py"),
        "radius": load_module("plot_dynamic_radius.py"),
        "latency": load_module("analyze_latency_scaling.py"),
        "centrality": load_module("analyze_centrality.py"),
        "no_table": "--no-table" in sys.argv,
    }

    print(f"\nFound {len(targets)} metric file(s) to analyze.")
    if search_all:
        print("Mode: --all (searching the repository)")
    elif args and os.path.isfile(os.path.abspath(args[0])):
        print("Mode: Single file")
    elif recursive or (args and os.path.isdir(os.path.abspath(args[0]))):
        print("Mode: Recursive (searching sub-directories)")
    else:
        print(f"Mode: Local Root (searching {os.path.basename(roots[0])} root only)")
        print("Tip: Use --recursive for deep search.")

    for t in targets:
        print(f"  * {os.path.relpath(t, REPO_ROOT)}")

    for path in targets:
        run_all_on_file(path, modules)

    print("\n" + "=" * 65)
    print(f"  Batch complete. {len(targets)} file(s) processed.")
    print("=" * 65 + "\n")
