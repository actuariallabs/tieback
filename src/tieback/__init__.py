"""tieback: join insurance extracts that were never meant to be joined, and
prove the result ties back to the totals.

    import tieback
    tables = tieback.read(["policies.csv", "vehicles.csv", "claims.csv"])
    book, plan = tieback.assemble(tables)
    print(tieback.report(plan))
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from tieback.keys import (
    JoinCandidate,
    JoinDiagnostics,
    JoinSpec,
    ReconciliationResult,
    detect_join_keys,
    execute_join,
    normalize_key,
)
from tieback.plan import KeyPair, Plan, Step, Window, assemble, parse_dates, replay
from tieback.report import TieOut, check_total, load_plan, report, save_plan

__version__ = "0.2.1"

__all__ = [
    "JoinCandidate", "JoinDiagnostics", "JoinSpec", "KeyPair", "Plan", "ReconciliationResult", "Step",
    "TieOut", "Window", "assemble", "check_total", "detect_join_keys", "execute_join", "load_plan",
    "normalize_key", "parse_dates", "read", "replay", "report", "save_plan",
]


def read(paths: list[str | Path]) -> dict[str, pl.DataFrame]:
    """Read CSV or Parquet files into the {name: frame} mapping `assemble` takes.
    Text dates are parsed later, by the plan. Ids that differ only by a prefix
    or leading zeros ('ON-0482113' and 482113) are matched by the plan too."""
    out: dict[str, pl.DataFrame] = {}
    for p in map(Path, paths):
        if p.name in out:
            raise ValueError(f"Two files are named {p.name}; rename one.")
        if p.suffix.lower() == ".parquet":
            out[p.name] = pl.read_parquet(p)
        else:
            out[p.name] = _read_text(p)
    return out


def _read_text(p: Path) -> pl.DataFrame:
    """A delimited text extract as systems export it: comma, semicolon (with decimal commas),
    tab or pipe separated; UTF-8, with or without a byte-order mark, or Windows-1252 / Latin-1."""
    raw = p.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace") if b"\x81" not in raw else raw.decode("latin-1")
    head = text.split("\n", 1)[0]
    sep = max([",", ";", "\t", "|"], key=head.count) if head else ","
    names = [c.strip().strip('"') for c in head.rstrip("\r").split(sep)]
    twice = sorted({c for c in names if c and names.count(c) > 1})
    if twice:
        raise ValueError(f"{p.name} has more than one column named {', '.join(twice)}; rename them so each is read.")
    df = pl.read_csv(text.encode(), separator=sep, infer_schema_length=10_000)
    if sep != ",":  # decimal commas ('1250,50') are only possible when the comma is not the separator
        dec = r"^\s*-?\d{1,3}(\.\d{3})*,\d+\s*$|^\s*-?\d+,\d+\s*$"
        for c in [c for c, t in df.schema.items() if t == pl.Utf8]:
            v = df[c].drop_nulls()
            if v.len() and v.str.contains(dec).all() and not v.str.contains(r"^\s*-?0\d").any():  # '0482113,1' is a key
                df = df.with_columns(pl.col(c).str.strip_chars().str.replace_all(r"\.", "").str.replace(",", ".").cast(pl.Float64))
    return df
