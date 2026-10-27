# Analysis Utilities

Standalone post-processing scripts for YOLF experiment output. They read
`processing_metrics.jsonl` records (or saved result JSON files) and write
reports next to the data they analyse.

These utilities are **not** part of the installed `yolf` wheel. Run them from a
repository checkout.

## Requirements

```bash
python -m pip install matplotlib pandas seaborn
```

## Scripts

| Script | Input | Output |
| :--- | :--- | :--- |
| `compute_processing_stats.py` | `processing_metrics.jsonl` | Text summary table (no figure) |
| `plot_dynamic_radius.py` | `processing_metrics.jsonl` | Radius and alpha trace plot |
| `analyze_latency_scaling.py` | `processing_metrics.jsonl` | Latency versus tile-budget plot |
| `analyze_centrality.py` | `processing_metrics.jsonl` | Four-panel centrality-NMS report |
| `plot_yolf_metrics.py` | Directory of result `*.json` files | Objects-versus-tiles violin plot |
| `run_all.py` | Directory tree or metrics file | Runs the four metrics reports above |

## Usage

Run every report for the metrics files in the current directory:

```bash
python scripts/analysis/run_all.py
```

Scan a results tree recursively:

```bash
python scripts/analysis/run_all.py path/to/results --recursive
```

Analyse a single metrics file:

```bash
python scripts/analysis/run_all.py path/to/processing_metrics.jsonl
```

Scan the whole repository while skipping `ref/`, `weights/`, `tmp/`, and build
caches:

```bash
python scripts/analysis/run_all.py --all
```

Use `--no-table` to skip the text summary. Run any script with `--help` or open
it directly to see its standalone usage.

The violin plot has a separate input format:

```bash
python scripts/analysis/plot_yolf_metrics.py path/to/result-json-directory
```
