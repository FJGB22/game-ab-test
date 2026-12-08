import duckdb
import pandas as pd
import pytest

from src.db import load

# Six hand-made players, so every expected number can be checked by eye.
PLAYERS = pd.DataFrame(
    {
        "userid": [1, 2, 3, 4, 5, 6],
        "version": ["gate_30", "gate_30", "gate_30", "gate_40", "gate_40", "gate_40"],
        "sum_gamerounds": [0, 10, 50, 5, 20, 35],
        "retention_1": [False, True, True, False, True, True],
        "retention_7": [False, False, True, False, False, False],
    }
)


def summary(df: pd.DataFrame) -> dict:
    con = duckdb.connect()
    load(con, df)
    return {r["grp"]: r for r in con.sql("SELECT * FROM group_summary").df().to_dict("records")}


def test_group_summary_counts():
    s = summary(PLAYERS)
    assert s["control"]["players"] == 3
    assert s["control"]["retained_1"] == 2
    assert s["control"]["retained_7"] == 1
    assert s["treatment"]["retained_7"] == 0


def test_group_summary_rates_and_rounds():
    s = summary(PLAYERS)
    assert s["control"]["rate_1"] == pytest.approx(0.6667)
    assert s["control"]["median_rounds"] == 10
    assert s["treatment"]["mean_rounds"] == pytest.approx(20.0)
    assert s["control"]["share_zero_rounds"] == pytest.approx(0.3333)
    assert s["treatment"]["share_zero_rounds"] == 0


def test_counts_are_whole_numbers():
    # The z-test takes counts; a float sneaking in from SUM would still run but hide a bug.
    s = summary(PLAYERS)
    assert isinstance(s["control"]["retained_7"], int)


def test_duplicate_player_is_rejected():
    dup = pd.concat([PLAYERS, PLAYERS.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        summary(dup)


def test_unknown_group_is_rejected():
    bad = PLAYERS.assign(version=["gate_30"] * 5 + ["gate_50"])
    with pytest.raises(ValueError, match="gate_50"):
        summary(bad)


def test_negative_rounds_are_rejected():
    bad = PLAYERS.assign(sum_gamerounds=[0, 10, 50, 5, 20, -1])
    with pytest.raises(ValueError, match="negative"):
        summary(bad)
