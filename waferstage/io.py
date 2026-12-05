"""Configuration loading, result files (HDF5 / CSV / JSON) and run provenance."""

from __future__ import annotations

import csv
import json
import os
import platform
import re
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

_NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")


def _coerce_numbers(obj):
    """PyYAML (YAML 1.1) reads ``1e-3`` as a string; convert such strings."""
    if isinstance(obj, dict):
        return {k: _coerce_numbers(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_coerce_numbers(v) for v in obj]
    if isinstance(obj, str) and _NUM.match(obj.strip()):
        return float(obj)
    return obj


def load_config(path: str | os.PathLike) -> dict:
    """Read a YAML config, converting numeric strings such as ``1e-3``."""
    with open(path) as fh:
        return _coerce_numbers(yaml.safe_load(fh))


def git_commit(path: str | os.PathLike = ".") -> str:
    """Current Git commit hash, ``+dirty`` if modified, or ``"unversioned"``."""
    try:
        h = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=path, capture_output=True, text=True, check=True
        ).stdout.strip()
        return h + ("+dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unversioned"


def run_metadata(config: dict | None = None, seed: int | None = None) -> dict:
    """Provenance record: config, commit, seed, versions, hardware, timestamp."""
    from importlib.metadata import PackageNotFoundError, version

    import matplotlib
    import scipy

    try:
        stage_version = version("wafer-stage-control")
    except PackageNotFoundError:  # pragma: no cover
        stage_version = "?"

    versions = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "wafer-stage-control": stage_version,
    }
    for mod in ("control", "pandas", "lithography"):
        try:
            versions[mod] = __import__(mod).__version__
        except (ImportError, AttributeError):
            pass
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(Path(__file__).resolve().parent),
        "seed": seed,
        "config": config,
        "versions": versions,
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
        },
    }


def save_h5(path: str | os.PathLike, arrays: dict, attrs: dict | None = None) -> None:
    """Write arrays (and scalar/JSON attributes) to an HDF5 file."""
    import h5py

    with h5py.File(path, "w") as f:
        for k, v in arrays.items():
            f.create_dataset(k, data=np.asarray(v), compression="gzip", compression_opts=4)
        for k, v in (attrs or {}).items():
            f.attrs[k] = v if isinstance(v, int | float | str) else json.dumps(v, default=str)


def load_h5(path: str | os.PathLike) -> dict:
    import h5py

    out: dict = {}
    with h5py.File(path, "r") as f:
        # nested keys such as "pattern/method" are stored as groups: flatten them back
        f.visititems(
            lambda k, v: out.__setitem__(k, v[()]) if isinstance(v, h5py.Dataset) else None
        )
        out["attrs"] = dict(f.attrs)
    return out


def save_csv(path: str | os.PathLike, rows: list[dict]) -> None:
    """Write a list of flat dictionaries as CSV (union of keys as header)."""
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys and not k.startswith("_")]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def save_json(path: str | os.PathLike, data) -> None:
    """Write JSON, converting numpy types and dataclasses."""

    def default(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if is_dataclass(o):
            return asdict(o)
        return str(o)

    with open(path, "w") as fh:
        json.dump(data, fh, indent=2, default=default)
