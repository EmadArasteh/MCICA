from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .activation_metrics import activation_preservation_metrics
from .transforms import apply_transform_from_array, invert_params_exact


@dataclass
class SanityCase:
    name: str
    passed: bool
    metrics: Dict[str, float]
    expectations: List[str]
    diagnostic_note: str


def _spatial_cluster(shape: tuple[int, int, int], mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    grid = np.indices(shape, dtype=np.float32)
    center = np.array([shape[0] * 0.52, shape[1] * 0.5, shape[2] * 0.58], dtype=np.float32)
    sigma = np.array([1.7, 1.9, 1.5], dtype=np.float32)
    q = ((grid[0] - center[0]) / sigma[0]) ** 2 + ((grid[1] - center[1]) / sigma[1]) ** 2 + ((grid[2] - center[2]) / sigma[2]) ** 2
    spatial = np.exp(-0.5 * q).astype(np.float32)
    spatial *= mask.astype(np.float32)
    cluster = (spatial >= 0.35 * float(np.max(spatial))) & mask
    spatial *= cluster.astype(np.float32)
    spatial /= float(np.max(spatial)) + 1e-8
    spatial *= 0.8
    return spatial.astype(np.float32), cluster.astype(bool)


def _synthetic_problem(seed: int = 0, shape: tuple[int, int, int] = (18, 18, 12), nt: int = 60) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    mask = np.zeros(shape, dtype=bool)
    mask[2:-2, 2:-2, 1:-1] = True
    a_spatial, cluster = _spatial_cluster(shape, mask)

    t = np.linspace(0.0, 3.0 * np.pi, nt, dtype=np.float32)
    h = np.maximum(np.sin(t - 0.3), 0.0).astype(np.float32)
    h = h / (float(np.max(h)) + 1e-8)

    clean = rng.normal(scale=0.0025, size=(nt,) + shape).astype(np.float32)
    true_a = h[:, None, None, None] * a_spatial[None, ...]
    v_true = clean + true_a

    params = rng.normal(scale=np.array([0.12, 0.10, 0.08, 0.28, 0.22, 0.20], dtype=np.float32), size=(nt, 6)).astype(np.float32)
    params[:, :3] = np.clip(params[:, :3], -0.25, 0.25)
    params[:, 3:] = np.clip(params[:, 3:], -0.7, 0.7)

    corr = np.empty_like(v_true)
    oracle = np.empty_like(v_true)
    for tt in range(nt):
        warped = apply_transform_from_array(v_true[tt], params[tt], order=3)
        corr[tt] = warped.astype(np.float32)
        oracle[tt] = apply_transform_from_array(warped.astype(np.float32), invert_params_exact(params[tt], shape), order=3).astype(np.float32)

    return {
        "clean": clean.astype(np.float32),
        "true_a": true_a.astype(np.float32),
        "v_true": v_true.astype(np.float32),
        "corr": corr.astype(np.float32),
        "oracle": oracle.astype(np.float32),
        "mask": mask,
        "cluster": cluster,
        "h": h.astype(np.float32),
        "a_spatial": a_spatial.astype(np.float32),
    }


def _note(expectations: List[tuple[bool, str]]) -> str:
    failures = [msg for ok, msg in expectations if not ok]
    if not failures:
        return "passed"
    return "; ".join(failures)


def _case(name: str, metrics: Dict[str, float], checks: List[tuple[bool, str]]) -> SanityCase:
    return SanityCase(
        name=name,
        passed=all(ok for ok, _ in checks),
        metrics=metrics,
        expectations=[msg for _, msg in checks],
        diagnostic_note=_note(checks),
    )


def run_activation_metric_sanity_suite(seed: int = 0) -> Dict[str, object]:
    p = _synthetic_problem(seed=seed)

    no_motion = activation_preservation_metrics(p["v_true"], p["clean"], p["true_a"], p["h"], p["mask"], p["cluster"])
    corrupted = activation_preservation_metrics(p["corr"], p["clean"], p["true_a"], p["h"], p["mask"], p["cluster"])
    oracle = activation_preservation_metrics(p["oracle"], p["clean"], p["true_a"], p["h"], p["mask"], p["cluster"])

    washed_v = p["clean"] + 0.5 * p["true_a"]
    amplified_v = p["clean"] + 1.3 * p["true_a"]
    washed = activation_preservation_metrics(washed_v, p["clean"], p["true_a"], p["h"], p["mask"], p["cluster"])
    amplified = activation_preservation_metrics(amplified_v, p["clean"], p["true_a"], p["h"], p["mask"], p["cluster"])

    outside_map = np.zeros_like(p["a_spatial"], dtype=np.float32)
    outside_map[3:8, 10:15, 3:8] = 0.75
    outside_map *= (~p["cluster"] & p["mask"]).astype(np.float32)
    false_outside_v = p["clean"] + p["true_a"] + p["h"][:, None, None, None] * outside_map[None, ...]
    false_outside = activation_preservation_metrics(false_outside_v, p["clean"], p["true_a"], p["h"], p["mask"], p["cluster"])

    cases = [
        _case(
            "no_motion_activation_only",
            no_motion,
            [
                (no_motion["activation_map_corr"] >= 0.995, "beta-map correlation should be close to 1"),
                (abs(no_motion["beta_attenuation"] - 1.0) <= 0.01, "beta attenuation should be close to 1"),
                (no_motion["false_activation_outside_cluster_mean_norm"] <= 1e-3, "false outside should stay near 0"),
            ],
        ),
        _case(
            "known_motion_plus_oracle_inverse",
            oracle,
            [
                (oracle["activation_map_corr"] >= 0.90, "Oracle beta-map correlation should remain high"),
                (abs(oracle["beta_attenuation"] - 1.0) <= 0.10, "Oracle attenuation should stay near 1"),
                (
                    oracle["false_activation_outside_cluster_mean_norm"] < max(0.05, corrupted["false_activation_outside_cluster_mean_norm"]),
                    "Oracle false outside should remain low relative to corrupted input",
                ),
            ],
        ),
        _case(
            "artificial_washing_x0.5",
            washed,
            [
                (abs(washed["beta_attenuation"] - 0.5) <= 0.05, "beta attenuation should be approximately 0.5"),
            ],
        ),
        _case(
            "artificial_amplification_x1.3",
            amplified,
            [
                (abs(amplified["beta_attenuation"] - 1.3) <= 0.05, "beta attenuation should be approximately 1.3"),
            ],
        ),
        _case(
            "artificial_false_outside_activation",
            false_outside,
            [
                (
                    false_outside["false_activation_outside_cluster_mean_norm"]
                    > no_motion["false_activation_outside_cluster_mean_norm"] + 0.05,
                    "false outside should increase when off-cluster activation is added",
                ),
                (
                    false_outside["activation_map_corr"] < no_motion["activation_map_corr"] - 0.05,
                    "whole-brain beta-map correlation should decrease when false outside grows",
                ),
            ],
        ),
    ]

    return {
        "seed": int(seed),
        "all_passed": all(case.passed for case in cases),
        "cases": [
            {
                "name": case.name,
                "passed": case.passed,
                "metrics": case.metrics,
                "expectations": case.expectations,
                "diagnostic_note": case.diagnostic_note,
            }
            for case in cases
        ],
        "oracle_reference": {
            "corrupted_metrics": corrupted,
            "oracle_metrics": oracle,
        },
    }


def render_activation_metric_sanity_report(summary: Dict[str, object]) -> str:
    lines = [
        "Activation metric sanity suite",
        "============================",
        f"seed: {summary.get('seed')}",
        f"all_passed: {summary.get('all_passed')}",
        "",
    ]
    for case in summary.get("cases", []):
        lines.append(f"- {case.get('name')}: {'PASS' if case.get('passed') else 'FAIL'}")
        lines.append(
            "  metrics: "
            + ", ".join(
                f"{k}={float(v):.4f}"
                for k, v in case.get("metrics", {}).items()
                if k in {"activation_map_corr", "beta_attenuation", "false_activation_outside_cluster_mean_norm"}
            )
        )
        lines.append(f"  note: {case.get('diagnostic_note')}")
    return "\n".join(lines) + "\n"
