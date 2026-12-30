"""Command-line interface: ``zoneimpact io <table.json>`` and ``zoneimpact did <panel.csv>``."""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Sequence

import numpy as np

from . import __version__
from .did import did, event_study, load_panel
from .fiscal import fiscal_summary
from .io_model import load_io
from .report import format_did_report, format_io_report

__all__ = ["build_parser", "main"]


def _clean(value: Any) -> Any:
    """Make nested results JSON-friendly (numpy types, NaN/inf -> null)."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _write_json(path: str, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_clean(payload), handle, indent=2)
        handle.write("\n")
    print(f"Results written to {path}")


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the ``zoneimpact`` command."""
    parser = argparse.ArgumentParser(
        prog="zoneimpact",
        description="Economic impact estimation for economic zones and industrial parks.",
    )
    parser.add_argument("--version", action="version", version=f"zoneimpact {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    io = sub.add_parser("io", help="input-output multipliers, impacts and jobs/fiscal summary")
    io.add_argument("table", help="path to an input-output JSON file")
    io.add_argument("--json", metavar="PATH", dest="json_path", help="also write results to a JSON file")

    dd = sub.add_parser("did", help="difference-in-differences on a region-year panel")
    dd.add_argument("panel", help="path to a CSV file with columns region, year, gdp, treated, post")
    dd.add_argument("--outcome", default="gdp", help="name of the outcome column (default: gdp)")
    dd.add_argument("--log", action="store_true", help="use the natural log of the outcome")
    dd.add_argument("--no-event-study", action="store_true", help="skip the event-study / pre-trend table")
    dd.add_argument("--json", metavar="PATH", dest="json_path", help="also write results to a JSON file")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        if args.command == "io":
            model, shock, tax_rates = load_io(args.table)
            impact = model.impacts(shock) if shock is not None else None
            fiscal = fiscal_summary(impact, tax_rates) if impact is not None else None
            print(format_io_report(model, impact, fiscal))
            if args.json_path:
                _write_json(
                    args.json_path,
                    {
                        "model": model.name,
                        "note": model.note,
                        "sectors": list(model.sectors),
                        "multipliers": model.multipliers(),
                        "impacts": impact.to_dict() if impact is not None else None,
                        "fiscal": fiscal,
                    },
                )
        else:
            panel = load_panel(args.panel, outcome=args.outcome, log=args.log)
            result = did(panel)
            events = None if args.no_event_study else event_study(panel)
            print(format_did_report(result, events))
            if args.json_path:
                _write_json(
                    args.json_path,
                    {"did": result.to_dict(), "event_study": events.to_dict() if events is not None else None},
                )
    except (ValueError, OSError) as exc:
        print(f"zoneimpact: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
