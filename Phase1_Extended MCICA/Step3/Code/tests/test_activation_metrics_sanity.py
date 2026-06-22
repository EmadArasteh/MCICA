"""
Lightweight regressions / sanity checks on activation-preservation metrics.

These tests verify the intended interpretation of the activation metrics in a
controlled synthetic setting before the full benchmark is interpreted.
"""

from __future__ import annotations

import pytest

from mcica.activation_metric_sanity import run_activation_metric_sanity_suite


@pytest.fixture(scope="module")
def sanity_summary() -> dict:
    return run_activation_metric_sanity_suite(seed=0)


def _case(summary: dict, name: str) -> dict:
    for case in summary["cases"]:
        if case["name"] == name:
            return case
    raise KeyError(name)


def test_sanity_suite_passes(sanity_summary: dict):
    assert sanity_summary["all_passed"], sanity_summary


def test_no_motion_activation_only_case(sanity_summary: dict):
    case = _case(sanity_summary, "no_motion_activation_only")
    assert case["passed"], case
    assert case["metrics"]["activation_map_corr"] >= 0.995
    assert abs(case["metrics"]["beta_attenuation"] - 1.0) <= 0.01
    assert case["metrics"]["false_activation_outside_cluster_mean_norm"] <= 1e-3


def test_known_motion_plus_oracle_inverse_case(sanity_summary: dict):
    case = _case(sanity_summary, "known_motion_plus_oracle_inverse")
    assert case["passed"], case
    assert case["metrics"]["activation_map_corr"] >= 0.90
    assert abs(case["metrics"]["beta_attenuation"] - 1.0) <= 0.10


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("artificial_washing_x0.5", 0.5),
        ("artificial_amplification_x1.3", 1.3),
    ],
)
def test_scaling_cases(sanity_summary: dict, name: str, expected: float):
    case = _case(sanity_summary, name)
    assert case["passed"], case
    assert abs(case["metrics"]["beta_attenuation"] - expected) <= 0.05


def test_false_outside_case(sanity_summary: dict):
    case = _case(sanity_summary, "artificial_false_outside_activation")
    base = _case(sanity_summary, "no_motion_activation_only")
    assert case["passed"], case
    assert case["metrics"]["false_activation_outside_cluster_mean_norm"] > base["metrics"]["false_activation_outside_cluster_mean_norm"] + 0.05
    assert case["metrics"]["activation_map_corr"] < base["metrics"]["activation_map_corr"] - 0.05
