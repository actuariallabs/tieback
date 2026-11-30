"""A claim whose rows go to different places is counted once, so the claim counts still add up
to the file (found by the launch tests: 5% of claim keys blanked broke the tie-out)."""

from __future__ import annotations

import polars as pl

import tieback
from tieback.demo import build


def _tables(tmp_path):
    build(tmp_path, n_policies=600, seed=3)
    return tieback.read(sorted(tmp_path.glob("*.csv")))


def _claims(plan):
    return next(s for s in plan.steps if s.table == "claims.csv").totals


def test_split_claim_is_counted_once(tmp_path):
    tables = _tables(tmp_path)
    c = tables["claims.csv"]
    multi = c.group_by("CLAIM_NO").len().filter(pl.col("len") > 1)["CLAIM_NO"].to_list()
    assert multi, "the sample book should have claims with more than one row"
    # blank the key on one row of each of ten multi-row claims: half of each claim cannot attach
    first_rows = c.with_row_index("i").filter(pl.col("CLAIM_NO").is_in(multi[:10])).group_by("CLAIM_NO").agg(pl.col("i").first())["i"]
    c = c.with_row_index("i").with_columns(
        pl.when(pl.col("i").is_in(first_rows)).then(None).otherwise(pl.col("POLICY_REF")).alias("POLICY_REF")).drop("i")
    tables["claims.csv"] = c
    _, plan = tieback.assemble(tables)
    t = _claims(plan)
    parts = t["units_attached"] + t["units_no_key"] + t["units_outside_window"] + t["units_ambiguous"]
    assert parts == t["units_in_file"] == c["CLAIM_NO"].n_unique()
    assert t["units_split"] >= 5  # some of the ten may have no row that attaches at all
    assert "more than one place" in tieback.report(plan)


def test_counts_tie_on_a_clean_book(tmp_path):
    _, plan = tieback.assemble(_tables(tmp_path))
    t = _claims(plan)
    assert t["units_attached"] + t["units_no_key"] + t["units_outside_window"] + t["units_ambiguous"] == t["units_in_file"]
    assert t["units_split"] == 0


def test_reads_the_formats_systems_export(tmp_path):
    rows = [["POLICY_NO", "REGION", "PREMIUM"], ["ON-1", "Montréal", "1250,50"], ["ON-2", "Québec", "980,00"]]
    (tmp_path / "semi.csv").write_bytes("\n".join(";".join(r) for r in rows).encode("cp1252"))
    (tmp_path / "tab.csv").write_text("\n".join("\t".join(r) for r in rows).replace(",", "."), encoding="utf-8-sig")
    t = tieback.read([tmp_path / "semi.csv", tmp_path / "tab.csv"])
    for df in t.values():
        assert df.columns == ["POLICY_NO", "REGION", "PREMIUM"]
        assert df["REGION"].to_list() == ["Montréal", "Québec"]
    assert t["semi.csv"]["PREMIUM"].to_list() == [1250.5, 980.0]


def test_empty_and_single_column_files_say_why(tmp_path):
    tables = _tables(tmp_path)
    tables["claims.csv"] = tables["claims.csv"].head(0)
    _, plan = tieback.assemble(tables)
    assert "no rows" in next(u["reason"] for u in plan.unresolved if u["table"] == "claims.csv")
    tables = _tables(tmp_path)
    tables["claims.csv"] = pl.DataFrame({"CLAIM_NO;POLICY_REF;LOSS_DATE": ["a;b;c"]})
    _, plan = tieback.assemble(tables)
    assert "separator" in next(u["reason"] for u in plan.unresolved if u["table"] == "claims.csv")


def test_duplicate_column_names_are_refused(tmp_path):
    (tmp_path / "claims.csv").write_text("CLAIM_NO,INCURRED,INCURRED\nC1,100,90\n")
    import pytest
    with pytest.raises(ValueError, match="more than one column named INCURRED"):
        tieback.read([tmp_path / "claims.csv"])


def test_semicolon_file_with_decimal_points_joins(tmp_path):
    tables = _tables(tmp_path)
    d = tmp_path / "semi"; d.mkdir()
    for name, df in tables.items():
        df.write_csv(d / name, separator=";")
    _, plan = tieback.assemble(tieback.read(sorted(d.glob("*.csv"))))
    assert not plan.unresolved and plan.totals["exposure_in"] > 0
