from __future__ import annotations

import argparse
import json
from pathlib import Path

from bloodhound.hashing import sha256_file
from bloodhound.errors import IntegrityError


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify BloodhoundDesk run integrity (hashes + snapshot).")
    ap.add_argument("--run-dir", required=True, help="Run directory produced by optimized_backtest.")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    meta_path = run_dir / "meta.json"
    if not meta_path.exists():
        raise SystemExit("meta.json missing in run-dir")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    daily = run_dir / "daily.csv"
    trades = run_dir / "trades.csv"
    metrics = run_dir / "metrics.json"
    snap_manifest = run_dir / "snapshot" / "manifest.json"

    expected = {
        "sha256_daily": meta.get("sha256_daily"),
        "sha256_trades": meta.get("sha256_trades"),
        "sha256_metrics": meta.get("sha256_metrics"),
        "sha256_snapshot_manifest": meta.get("sha256_snapshot_manifest"),
    }

    actual = {
        "sha256_daily": sha256_file(daily),
        "sha256_trades": sha256_file(trades),
        "sha256_metrics": sha256_file(metrics),
        "sha256_snapshot_manifest": sha256_file(snap_manifest),
    }

    for k in expected:
        if expected[k] != actual[k]:
            raise IntegrityError("Integrity check failed (hash mismatch)", {"field": k, "expected": expected[k], "actual": actual[k]})

    # Verify snapshot manifest itself matches snapshot content
    manifest = json.loads(snap_manifest.read_text(encoding="utf-8"))
    snap_dir = run_dir / "snapshot"
    for rel, h in manifest.items():
        p = snap_dir / rel
        if not p.exists():
            raise IntegrityError("Snapshot file missing", {"file": rel})
        hh = sha256_file(p)
        if hh != h:
            raise IntegrityError("Snapshot hash mismatch", {"file": rel, "expected": h, "actual": hh})

    print(json.dumps({"ok": True, "run_dir": str(run_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
