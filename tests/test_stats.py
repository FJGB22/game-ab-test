import numpy as np
import pytest
from statsmodels.stats.proportion import proportions_ztest

from src import stats


def test_srm_balanced_split_passes():
    assert stats.srm_pvalue(5_000, 5_000) == pytest.approx(1.0)


def test_srm_flags_a_55_45_split():
    assert stats.srm_pvalue(5_500, 4_500) < 1e-10


def test_srm_respects_planned_share():
    # 90/10 was the plan here, so a 9,000 / 1,000 split is exactly right.
    assert stats.srm_pvalue(9_000, 1_000, expected_share=0.9) == pytest.approx(1.0)


def test_z_test_matches_statsmodels():
    r = stats.two_proportion_test(200, 1_000, 260, 1_100)
    z, p = proportions_ztest([260, 200], [1_100, 1_000])
    assert r.z == pytest.approx(z)
    assert r.p_value == pytest.approx(p)


def test_difference_is_treatment_minus_control():
    r = stats.two_proportion_test(100, 1_000, 150, 1_000)
    assert r.diff == pytest.approx(0.05)
    assert r.z > 0


def test_confidence_interval_by_hand():
    # p_c = 0.10, p_t = 0.15, n = 1,000 each:
    # se = sqrt(0.10*0.90/1000 + 0.15*0.85/1000) = 0.014748, half-width = 1.959964 * se
    r = stats.two_proportion_test(100, 1_000, 150, 1_000)
    half = 1.959964 * np.sqrt(0.10 * 0.90 / 1_000 + 0.15 * 0.85 / 1_000)
    assert r.ci_low == pytest.approx(0.05 - half, abs=1e-6)
    assert r.ci_high == pytest.approx(0.05 + half, abs=1e-6)


def test_identical_groups_give_no_evidence():
    r = stats.two_proportion_test(300, 1_000, 300, 1_000)
    assert r.diff == 0
    assert r.p_value == pytest.approx(1.0)


def test_bootstrap_is_reproducible_and_close_to_wald():
    args = (8_502, 44_700, 8_279, 45_489)
    first = stats.bootstrap_diff_ci(*args, seed=1)
    assert first == stats.bootstrap_diff_ci(*args, seed=1)
    wald = stats.two_proportion_test(*args)
    # With this many players the two intervals should agree to within 0.05 pp.
    assert first[0] == pytest.approx(wald.ci_low, abs=5e-4)
    assert first[1] == pytest.approx(wald.ci_high, abs=5e-4)


def test_holm_known_example():
    # Sorted: 0.01*3 = 0.03, 0.02*2 = 0.04, 0.04*1 = 0.04 (kept at the running max).
    assert stats.holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])


def test_holm_never_exceeds_one():
    assert stats.holm([0.6, 0.9]) == pytest.approx([1.0, 1.0])


def test_required_n_textbook_value():
    # 10% -> 12% at alpha 0.05 and 80% power needs 3,841 per group (standard formula).
    assert stats.required_n(0.10, 0.02) == 3_841


def test_smaller_effects_need_more_players():
    assert stats.required_n(0.19, 0.005) > stats.required_n(0.19, 0.01)


def test_mde_and_required_n_agree():
    mde = stats.minimum_detectable_effect(0.19, 45_000)
    assert stats.required_n(0.19, mde) <= 45_000
    assert stats.required_n(0.19, mde * 0.99) > 45_000


def test_aa_false_positive_rate_is_near_alpha():
    rng = np.random.default_rng(42)
    outcomes = rng.binomial(1, 0.2, 20_000)
    rate = stats.aa_false_positive_rate(outcomes, n_sims=1_000, seed=7)
    # 1,000 simulations: the standard error around 5% is about 0.7 pp.
    assert 0.03 <= rate <= 0.07


def test_rounds_test_detects_a_clear_shift():
    rng = np.random.default_rng(0)
    control = rng.poisson(20, 2_000)
    assert stats.rounds_test(control, control + 5) < 1e-6
    assert stats.rounds_test(control, control.copy()) == pytest.approx(1.0)
