"""Load the raw CSV into DuckDB and build the SQL views in order."""

from pathlib import Path

import duckdb
import pandas as pd

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"
EXPECTED_COLUMNS = ["userid", "version", "sum_gamerounds", "retention_1", "retention_7"]
GROUPS = {"gate_30", "gate_40"}


def validate(df: pd.DataFrame) -> None:
    """Stop early on data that would make every later number wrong."""
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"unexpected columns: {list(df.columns)}")
    if df["userid"].duplicated().any():
        # A player counted twice, or in both groups, breaks the independence the tests assume.
        raise ValueError("duplicate userid")
    unknown = set(df["version"]) - GROUPS
    if unknown:
        raise ValueError(f"unknown version labels: {sorted(unknown)}")
    if df.isna().any().any():
        raise ValueError("missing values")
    if (df["sum_gamerounds"] < 0).any():
        raise ValueError("negative game rounds")


def load(con: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> None:
    validate(df)
    con.register("raw_df", df)
    con.execute("CREATE OR REPLACE TABLE raw AS SELECT * FROM raw_df")
    con.unregister("raw_df")
    for path in sorted(SQL_DIR.glob("*.sql")):
        try:
            con.execute(path.read_text(encoding="utf-8"))
        except duckdb.Error as err:
            raise RuntimeError(f"{path.name} failed: {err}") from err


def load_csv(con: duckdb.DuckDBPyConnection, path: str | Path) -> None:
    load(con, pd.read_csv(path))
