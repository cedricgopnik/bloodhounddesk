from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
import json
import time

import pandas as pd

from .hashing import sha256_file, sha256_bytes


@dataclass(frozen=True)
class RunPaths:
    run_dir: Path
    daily_csv: Path
    trades_csv: Path
    metrics_json: Path
    meta_json: Path
    snapshot_dir: Path
    snapshot_manifest: Path


def make_run_dir(runs_dir: str | Path, name: Optional[str] = None) -> RunPaths:
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    if not name:
        name = time.strftime("run_%Y%m%d_%H%M%S")
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True, exist_ok=False)

    snap = run_dir / "snapshot"
    snap.mkdir(parents=True, exist_ok=True)

    return RunPaths(
        run_dir=run_dir,
        daily_csv=run_dir / "daily.csv",
        trades_csv=run_dir / "trades.csv",
        metrics_json=run_dir / "metrics.json",
        meta_json=run_dir / "meta.json",
        snapshot_dir=snap,
        snapshot_manifest=snap / "manifest.json",
    )


def write_snapshot_manifest(snapshot_dir: Path) -> Dict[str, str]:
    manifest: Dict[str, str] = {}
    for p in sorted(snapshot_dir.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(snapshot_dir))
            manifest[rel] = sha256_file(p)
    return manifest


def write_run_artifacts(
    *,
    paths: RunPaths,
    daily: pd.DataFrame,
    trades: pd.DataFrame,
    metrics: Dict[str, Any],
    meta: Dict[str, Any],
) -> None:
    # Write primary artifacts
    daily.to_csv(paths.daily_csv, index=False)
    trades.to_csv(paths.trades_csv, index=False)
    paths.metrics_json.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")

    # Snapshot the exact artifacts
    shutil = __import__("shutil")
    shutil.copy2(paths.daily_csv, paths.snapshot_dir / "daily.csv")
    shutil.copy2(paths.trades_csv, paths.snapshot_dir / "trades.csv")
    shutil.copy2(paths.metrics_json, paths.snapshot_dir / "metrics.json")

    manifest = write_snapshot_manifest(paths.snapshot_dir)
    paths.snapshot_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    # Meta: hashes + metadata
    meta_out = dict(meta)
    meta_out.update(
        {
            "sha256_daily": sha256_file(paths.daily_csv),
            "sha256_trades": sha256_file(paths.trades_csv),
            "sha256_metrics": sha256_file(paths.metrics_json),
            "sha256_snapshot_manifest": sha256_file(paths.snapshot_manifest),
        }
    )
    paths.meta_json.write_text(json.dumps(meta_out, indent=2, sort_keys=True), encoding="utf-8")
