import json


class EvalReport:
    """Generate text, JSON, and CSV reports from evaluation results."""

    def __init__(self, results):
        """Initialize with compute_map() output dict."""
        self.results = results
        self._per_class = results.get("per_class", {})

    def text_summary(self):
        """Format evaluation results as a readable text table."""
        lines = []
        lines.append("=" * 60)
        lines.append("EVALUATION RESULTS")
        lines.append("=" * 60)
        lines.append("")
        lines.append(f"mAP    : {self.results.get('mAP', 0):.4f}")
        lines.append(f"mAP@50 : {self.results.get('mAP50', 0):.4f}")
        lines.append(f"mAP@75 : {self.results.get('mAP75', 0):.4f}")
        lines.append("")
        lines.append("-" * 60)
        lines.append(f"{'Class':<20s} {'AP':>8s} {'AP@50':>8s} {'AP@75':>8s}")
        lines.append("-" * 60)

        for cls, metrics in sorted(self._per_class.items()):
            lines.append(
                f"{cls:<20s} {metrics.get('AP', 0):8.4f} "
                f"{metrics.get('AP50', 0):8.4f} {metrics.get('AP75', 0):8.4f}"
            )
        lines.append("-" * 60)
        return "\n".join(lines)

    def to_json(self, filepath=None):
        """Export results as JSON. If filepath is given, write to disk."""
        data = {
            "mAP": self.results.get("mAP", 0.0),
            "mAP50": self.results.get("mAP50", 0.0),
            "mAP75": self.results.get("mAP75", 0.0),
            "per_class": self._per_class,
        }
        if filepath:
            with open(filepath, "w") as f:
                json.dump(data, f, indent=2)
        return json.dumps(data, indent=2)

    def to_csv(self, filepath=None):
        """Export per-class metrics as CSV."""
        lines = ["class,AP,AP50,AP75"]
        for cls, metrics in sorted(self._per_class.items()):
            lines.append(
                f"{cls},{metrics.get('AP', 0):.4f},"
                f"{metrics.get('AP50', 0):.4f},{metrics.get('AP75', 0):.4f}"
            )
        output = "\n".join(lines)
        if filepath:
            with open(filepath, "w") as f:
                f.write(output)
        return output
