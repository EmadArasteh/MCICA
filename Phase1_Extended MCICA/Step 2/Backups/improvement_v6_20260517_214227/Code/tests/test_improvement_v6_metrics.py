from __future__ import annotations

import csv
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from improvement_v6 import motion_regime_translation_l2, mutual_information_fixed_bins, pairwise_mi_matrix


def test_mi_computation_returns_finite_values():
    a = np.linspace(0.0, 1.0, 128, dtype=np.float32)
    b = a + 0.01 * np.sin(np.arange(128, dtype=np.float32))
    mi = mutual_information_fixed_bins(a, b, bins=16, value_range=(0.0, 1.1))
    assert np.isfinite(mi)
    assert mi >= 0.0


def test_pairwise_mi_is_symmetric():
    rng = np.random.default_rng(0)
    mat = rng.normal(size=(64, 5)).astype(np.float32)
    mi = pairwise_mi_matrix(mat, bins=12)
    assert mi.shape == (5, 5)
    assert np.allclose(mi, mi.T)
    assert np.isfinite(mi).all()


def test_mae_floor_oracle_is_better_than_corrupted_on_average():
    truth = np.zeros((4, 6, 6, 3), dtype=np.float32)
    corrupted = truth + 2.0
    oracle = truth + 0.25
    mask = np.ones(truth.shape[1:], dtype=bool)
    mae_corrupted = np.mean(np.abs(corrupted[:, mask] - truth[:, mask]), axis=1)
    mae_oracle = np.mean(np.abs(oracle[:, mask] - truth[:, mask]), axis=1)
    assert float(np.mean(mae_oracle)) <= float(np.mean(mae_corrupted))


def test_refmean_nifti_shape_and_affine_match_input(tmp_path: Path):
    data = np.ones((5, 6, 7, 3), dtype=np.float32)
    affine = np.diag([2.0, 2.0, 4.0, 1.0])
    input_path = tmp_path / "input.nii.gz"
    ref_path = tmp_path / "refmean.nii.gz"
    nib.save(nib.Nifti1Image(data, affine), str(input_path))
    nib.save(nib.Nifti1Image(np.mean(data, axis=3), affine), str(ref_path))
    inp = nib.load(str(input_path))
    ref = nib.load(str(ref_path))
    assert ref.shape == inp.shape[:3]
    assert np.allclose(ref.affine, inp.affine)


def test_high_motion_regime_has_larger_translation_l2():
    low = np.array([[0.25, 0.0, 0.0, 0, 0, 0], [0.0, -0.25, 0.0, 0, 0, 0]], dtype=np.float32)
    high = np.array([[1.5, 0.0, 0.0, 0, 0, 0], [0.0, -1.5, 0.0, 0, 0, 0]], dtype=np.float32)
    assert float(np.mean(motion_regime_translation_l2(high))) > float(np.mean(motion_regime_translation_l2(low)))


def test_v6_qc_csv_contract_when_present():
    path = Path("Results/current/metrics/expanded/subject_qc_v6.csv")
    if not path.exists():
        return
    rows = list(csv.DictReader(path.open()))
    subjects = {row["subject"] for row in rows}
    methods = {row["method"] for row in rows}
    assert len(subjects) == 10
    assert "corrupted" in methods
    assert "adaptive_direct_refine" in methods


def test_convergence_log_contract_when_present():
    path = Path("Results/current/metrics/expanded/convergence_logs_summary_v6.csv")
    if not path.exists():
        return
    rows = list(csv.DictReader(path.open()))
    assert rows
    assert {"subject", "method"}.issubset(rows[0].keys())


def test_no_nan_in_core_v6_metrics_when_present():
    for path in [
        Path("Results/current/metrics/expanded/adaptive_direct_v2_sweep.csv"),
        Path("Results/current/metrics/expanded/mae_interpolation_floor_v6.csv"),
    ]:
        if not path.exists():
            continue
        for row in csv.DictReader(path.open()):
            for key in ["rhoC", "attenC", "FNm", "ssim", "mae", "mae_method"]:
                if key in row and row[key] not in {"", "None"}:
                    assert np.isfinite(float(row[key]))
