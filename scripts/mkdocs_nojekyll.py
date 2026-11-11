"""MkDocs hook: keep the built Pages folder Jekyll-free."""

from pathlib import Path


def on_post_build(config):
    site_dir = Path(config["site_dir"])
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / ".nojekyll").write_text("", encoding="utf-8")
