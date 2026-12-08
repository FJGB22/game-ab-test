"""Cookie Cats A/B test: does moving the first gate from level 30 to 40 change retention?

python run.py data/cookie_cats.csv
"""

import argparse
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")  # write files only; no window needed
import matplotlib.pyplot as plt  # noqa: E402

from src import stats  # noqa: E402
from src.db import load_csv  # noqa: E402

ALPHA = 0.05
PRIMARY = "retained_7"  # chosen before looking at the results; see README


def pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def pp(x: float) -> str:
    return f"{x * 100:+.2f} pp"


def column(con: duckdb.DuckDBPyConnection, grp: str, name: str):
    """One column of the players view, for one group, as a NumPy array."""
    return con.execute(f"SELECT {name} FROM players WHERE grp = ?", [grp]).fetchnumpy()[name]


def save_chart(results: dict, path: Path) -> None:
    labels = {"retained_1": "1-day retention", "retained_7": "7-day retention"}
    fig, ax = plt.subplots(figsize=(7, 2.6))
    for y, r in enumerate(results.values()):
        colour = "#c0392b" if r.ci_high < 0 else "#7f8c8d"
        ax.errorbar(
            r.diff * 100,
            y,
            xerr=[[(r.diff - r.ci_low) * 100], [(r.ci_high - r.diff) * 100]],
            fmt="o",
            color=colour,
            capsize=5,
            markersize=7,
        )
        ax.annotate(
            f"{r.diff * 100:+.2f} pp",
            (r.diff * 100, y),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=9,
            color=colour,
        )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(range(len(results)), [labels[m] for m in results])
    ax.set_ylim(-0.6, len(results) - 0.4)
    ax.set_xlabel("Gate 40 minus gate 30, percentage points (95% CI)")
    ax.set_title("Moving the gate to level 40: change in retention", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", help="path to cookie_cats.csv")
    args = parser.parse_args()

    con = duckdb.connect()
    load_csv(con, args.data)
    summary = con.sql("SELECT * FROM group_summary").df()
    print(summary.to_string(index=False), "\n")

    rows = {r["grp"]: r for r in summary.to_dict("records")}
    c, t = rows["control"], rows["treatment"]
    lines = ["# Results", ""]

    # 1. Check the split before trusting any comparison.
    srm_p = stats.srm_pvalue(c["players"], t["players"])
    lines += [
        "## 1. Sample ratio check",
        (
            f"control {c['players']:,} vs treatment {t['players']:,} players; "
            f"chi-square p = {srm_p:.4f} against a 50/50 split."
        ),
        "",
    ]

    # 2. Retention: z-test, Wald CI and a bootstrap CI as a cross-check.
    results = {}
    lines += [
        "## 2. Retention",
        "",
        "| Metric | Gate 30 | Gate 40 | Difference | 95% CI | Bootstrap 95% CI | p-value |",
        "|---|---:|---:|---:|---|---|---:|",
    ]
    for metric in ("retained_1", "retained_7"):
        r = stats.two_proportion_test(c[metric], c["players"], t[metric], t["players"], ALPHA)
        b_low, b_high = stats.bootstrap_diff_ci(c[metric], c["players"], t[metric], t["players"])
        results[metric] = r
        lines.append(
            f"| {metric} | {pct(r.rate_control)} | {pct(r.rate_treatment)} | {pp(r.diff)} | "
            f"[{pp(r.ci_low)}, {pp(r.ci_high)}] | [{pp(b_low)}, {pp(b_high)}] | {r.p_value:.4f} |"
        )

    # 3. Engagement: rank test, because rounds are heavily skewed.
    rounds_p = stats.rounds_test(
        column(con, "control", "rounds"), column(con, "treatment", "rounds")
    )
    lines += [
        "",
        "## 3. Game rounds in the first week",
        (
            f"median {c['median_rounds']:.0f} vs {t['median_rounds']:.0f}; "
            f"mean {c['mean_rounds']:.2f} vs {t['mean_rounds']:.2f}; "
            f"Mann-Whitney p = {rounds_p:.4f}"
        ),
        "",
    ]

    # 4. Three metrics tested, so correct for multiple comparisons.
    names = ["retained_1", "retained_7", "rounds"]
    raw_p = [results["retained_1"].p_value, results["retained_7"].p_value, rounds_p]
    lines += [
        "## 4. Holm correction across the three metrics",
        "",
        "| Metric | p-value | Holm-adjusted |",
        "|---|---:|---:|",
    ]
    for name, p, adj in zip(names, raw_p, stats.holm(raw_p), strict=True):
        lines.append(f"| {name} | {p:.4f} | {adj:.4f} |")

    # 5. Was the test big enough, and does the test itself behave on data with no effect?
    base = results[PRIMARY].rate_control
    n_small = min(c["players"], t["players"])
    mde = stats.minimum_detectable_effect(base, n_small, ALPHA)
    fpr = stats.aa_false_positive_rate(column(con, "control", PRIMARY), n_sims=2_000, alpha=ALPHA)
    lines += [
        "",
        "## 5. Power and A/A check",
        (
            f"With {n_small:,} players per group and a {pct(base)} baseline, the test could "
            f"detect a change of about {mde * 100:.2f} pp in 7-day retention with 80% power."
        ),
        (
            f"A/A check: in 2,000 random splits of the gate 30 players, {fpr:.1%} were "
            f"'significant' at alpha = {ALPHA} (expected about {ALPHA:.0%})."
        ),
    ]

    report = "\n".join(lines) + "\n"
    print(report)
    out = Path("report")
    out.mkdir(exist_ok=True)
    (out / "results.md").write_text(report, encoding="utf-8")
    docs = Path("docs")
    docs.mkdir(exist_ok=True)
    save_chart(results, docs / "retention_diff.png")
    print(f"saved {out / 'results.md'} and {docs / 'retention_diff.png'}")


if __name__ == "__main__":
    main()
