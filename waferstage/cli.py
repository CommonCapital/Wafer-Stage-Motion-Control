"""Command-line interface.

Examples::

    python -m waferstage simulate --config configs/benchmark_step.yaml
    python -m waferstage compare --config configs/tracking.yaml
    python -m waferstage montecarlo --config configs/montecarlo.yaml
    python -m waferstage twin --config configs/twin.yaml
    python -m waferstage validate
    python -m waferstage info
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

KEYS = (
    "controller",
    "rms_error_move",
    "peak_error_move",
    "rms_error_after",
    "settling_time",
    "overshoot_pct",
    "force_peak",
    "limit_violation",
    "stable_linear",
    "phase_margin_deg",
    "gain_margin_db",
    "rms_improvement_pct",
)


def _out_dir(args, cfg: dict) -> Path:
    if args.out:
        return Path(args.out)
    return Path(cfg.get("output", {}).get("dir", f"results/{cfg.get('name', 'run')}"))


def _fmt(v):
    if isinstance(v, bool | np.bool_):
        return "yes" if v else "no"
    if isinstance(v, float | np.floating):
        return f"{v:.3g}"
    return str(v)


def _table(rows: list[dict], keys) -> str:
    keys = [k for k in keys if any(k in r for r in rows)]
    cells = [[_fmt(r.get(k, "")) for k in keys] for r in rows]
    w = [max(len(k), *(len(c[i]) for c in cells)) for i, k in enumerate(keys)]
    line = "  ".join(k.ljust(w[i]) for i, k in enumerate(keys))
    body = ["  ".join(c[i].ljust(w[i]) for i in range(len(keys))) for c in cells]
    return "\n".join([line, "-" * len(line), *body])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="waferstage", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, helptext in (
        ("simulate", "one controller: trace, metrics and margins"),
        ("compare", "several controllers on the same plant and reference"),
        ("montecarlo", "seeded Monte Carlo robustness trials and parameter sweeps"),
        ("twin", "lithography digital twin: scan error -> image -> CD / EPE"),
    ):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--config", required=True, help="YAML configuration file")
        p.add_argument("--out", help="output directory (default: output.dir in the config)")
        p.add_argument("--no-plots", action="store_true", help="skip PNG figures")
        if name == "montecarlo":
            p.add_argument("--trials", type=int, help="override montecarlo.n")
    sub.add_parser("validate", help="run the analytic validation suite")
    sub.add_parser("info", help="versions and environment")
    args = ap.parse_args(argv)

    if args.cmd == "info":
        from .io import run_metadata

        md = run_metadata()
        md.pop("config")
        print(json.dumps(md, indent=2))
        return 0
    if args.cmd == "validate":
        from .validation import run_validation

        rows = run_validation(lambda i, n, t: print(f"[{i + 1}/{n}] {t} ...", flush=True))
        bad = 0
        print()
        for r in rows:
            status = "SKIP" if r["passed"] is None else ("PASS" if r["passed"] else "FAIL")
            bad += r["passed"] is False
            meas = "n/a" if r["measured"] is None else f"{r['measured']:.3e}"
            print(f"{status}  {r['check']:<44s} {meas:>11s}  (tol {r['tolerance']:.0e})")
        print(f"\n{len(rows) - bad}/{len(rows)} checks passed or skipped")
        return 1 if bad else 0

    from .io import load_config
    from .runner import run_comparison, run_montecarlo, run_simulation, run_twin

    cfg = load_config(args.config)
    out = _out_dir(args, cfg)
    plots = not args.no_plots
    if args.cmd == "simulate":
        m = run_simulation(cfg, out, plots)
        print(_table([m], KEYS))
    elif args.cmd == "compare":
        s = run_comparison(cfg, out, plots)
        print(f"baseline: {s['baseline']}  (improvement in {s['metric']})\n")
        print(_table(s["rows"], KEYS))
    elif args.cmd == "montecarlo":
        if args.trials:
            cfg.setdefault("montecarlo", {})["n"] = args.trials
        s = run_montecarlo(
            cfg,
            out,
            plots,
            progress=lambda i, n: print(f"\rtrial {i}/{n}", end="", file=sys.stderr),
        )
        print(file=sys.stderr)
        keys = list(dict.fromkeys(k for a in s["aggregate"] for k in a))
        print(_table(s["aggregate"], keys))
    else:
        s = run_twin(cfg, out, plots)
        keys = [
            "controller",
            "v_scan",
            "ma_x_nm",
            "msd_x_nm",
            "ma_y_nm",
            "msd_y_nm",
            "contrast_eff",
            "cd_nm",
            "cd_error_nm",
            "epe_rms_nm",
        ]
        print(_table(s["rows"], keys))
        if not s["litho"]:
            print("\n(lithography model not installed: pip install 'wafer-stage-control[twin]')")
    print(f"\nresults written to {out}/", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
