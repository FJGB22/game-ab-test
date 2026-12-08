"""Statistics for a two-group A/B test on conversion-style (0/1) metrics."""

from dataclasses import dataclass

import numpy as np
from scipy import stats


def srm_pvalue(n_control: int, n_treatment: int, expected_share: float = 0.5) -> float:
    """Sample ratio mismatch: chi-square test of the group sizes against the planned split."""
    total = n_control + n_treatment
    expected = [total * expected_share, total * (1 - expected_share)]
    return float(stats.chisquare([n_control, n_treatment], f_exp=expected).pvalue)


@dataclass(frozen=True)
class ProportionTest:
    rate_control: float
    rate_treatment: float
    diff: float  # treatment minus control, in proportion points
    ci_low: float
    ci_high: float
    z: float
    p_value: float


def two_proportion_test(
    x_control: int, n_control: int, x_treatment: int, n_treatment: int, alpha: float = 0.05
) -> ProportionTest:
    """Two-sided z-test for a difference in proportions, with a Wald confidence interval."""
    p_c = x_control / n_control
    p_t = x_treatment / n_treatment
    diff = p_t - p_c

    # The test assumes no difference, so it uses one pooled rate for the standard error.
    pooled = (x_control + x_treatment) / (n_control + n_treatment)
    se_pooled = np.sqrt(pooled * (1 - pooled) * (1 / n_control + 1 / n_treatment))
    z = diff / se_pooled
    p_value = 2 * stats.norm.sf(abs(z))

    # The interval describes the difference we observed, so each group keeps its own rate.
    se_diff = np.sqrt(p_c * (1 - p_c) / n_control + p_t * (1 - p_t) / n_treatment)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    return ProportionTest(
        rate_control=p_c,
        rate_treatment=p_t,
        diff=diff,
        ci_low=float(diff - z_crit * se_diff),
        ci_high=float(diff + z_crit * se_diff),
        z=float(z),
        p_value=float(p_value),
    )


def bootstrap_diff_ci(
    x_control: int,
    n_control: int,
    x_treatment: int,
    n_treatment: int,
    n_boot: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the difference in proportions.

    Resampling n players with replacement from a 0/1 column gives a binomial count, so the
    resamples are drawn as binomial counts instead of copying 45,000 rows 10,000 times.
    """
    rng = np.random.default_rng(seed)
    boot_c = rng.binomial(n_control, x_control / n_control, n_boot) / n_control
    boot_t = rng.binomial(n_treatment, x_treatment / n_treatment, n_boot) / n_treatment
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(boot_t - boot_c, [tail, 100 - tail])
    return float(low), float(high)


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, returned in the original order."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        # Smallest p is multiplied by m, the next by m-1, and so on; the running max keeps
        # the adjusted values in the same order as the raw ones.
        running_max = max(running_max, (m - rank) * p_values[idx])
        adjusted[idx] = min(1.0, running_max)
    return adjusted.tolist()


def required_n(base_rate: float, mde: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Players needed per group to detect an absolute change of `mde` from `base_rate`."""
    p1, p2 = base_rate, base_rate + mde
    p_bar = (p1 + p2) / 2
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    numerator = (
        z_alpha * np.sqrt(2 * p_bar * (1 - p_bar)) + z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    ) ** 2
    return int(np.ceil(numerator / mde**2))


def minimum_detectable_effect(
    base_rate: float, n_per_group: int, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Smallest absolute increase that `n_per_group` players can detect with the given power.

    Solved by bisection on required_n, so the two functions always agree with each other.
    """
    low, high = 1e-6, 1 - base_rate - 1e-6
    for _ in range(60):
        mid = (low + high) / 2
        if required_n(base_rate, mid, alpha, power) > n_per_group:
            low = mid
        else:
            high = mid
    return high


def aa_false_positive_rate(
    outcomes: np.ndarray, n_sims: int = 2_000, alpha: float = 0.05, seed: int = 0
) -> float:
    """Split one group's own players in two at random, many times, and count "significant" results.

    Both halves had the same experience, so a sound test should flag about `alpha` of the splits.
    """
    rng = np.random.default_rng(seed)
    outcomes = np.asarray(outcomes, dtype=int)
    n = len(outcomes)
    half = n // 2
    hits = 0
    for _ in range(n_sims):
        shuffled = rng.permutation(outcomes)
        x_a = int(shuffled[:half].sum())
        x_b = int(shuffled[half:].sum())
        if two_proportion_test(x_a, half, x_b, n - half).p_value < alpha:
            hits += 1
    return hits / n_sims


def rounds_test(control: np.ndarray, treatment: np.ndarray) -> float:
    """Mann-Whitney U p-value for game rounds.

    Rounds are heavily skewed (one player has almost 50,000), so a t-test on the mean would be
    driven by a handful of players; the rank test compares whole distributions instead.
    """
    return float(stats.mannwhitneyu(treatment, control, alternative="two-sided").pvalue)
