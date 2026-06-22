from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np


PROJECT_ROOT = Path(__file__).parents[2]
SCRIPT = PROJECT_ROOT / "HCP_validation/workflow/gate_j_resources.py"
SPEC = importlib.util.spec_from_file_location("gate_j_resources", SCRIPT)
WORKFLOW = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = WORKFLOW
SPEC.loader.exec_module(WORKFLOW)


def save(path: Path, data: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    image = nib.Nifti1Image(data, affine)
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    nib.save(image, path)
    return path


def test_tissue_label_sets_are_disjoint() -> None:
    labels = np.array(
        [4, 8, 41, 1001, 2001, 3001, 4001, 0],
        dtype=np.int32,
    )
    gm = WORKFLOW._is_gm(labels)
    wm = WORKFLOW._is_wm(labels)
    csf = WORKFLOW._is_csf(labels)
    assert not np.any(gm & wm)
    assert not np.any(gm & csf)
    assert not np.any(wm & csf)
    assert gm.tolist() == [False, True, False, True, True, False, False, False]
    assert wm.tolist() == [False, False, True, False, False, True, True, False]
    assert csf.tolist() == [True, False, False, False, False, False, False, False]


def test_prepare_resources_uses_shared_branch_coverage(
    tmp_path: Path,
    monkeypatch,
) -> None:
    data_root = tmp_path / "data"
    subject = data_root / "subjects/151526"
    shape = (12, 12, 12)
    labels = np.zeros(shape, dtype=np.int16)
    labels[:4] = 1001
    labels[4:8] = 3001
    labels[8:] = 4
    template = np.stack(
        [np.full(shape, index + 1, dtype=np.float32) for index in range(10)],
        axis=-1,
    )
    template_path = save(data_root / "resources/templates/template.nii.gz", template)
    save(subject / "MNINonLinear/ROIs/Atlas_wmparc.2.nii.gz", labels)
    save(subject / "MNINonLinear/ROIs/brainmask_fs.2.nii.gz", np.ones(shape))
    save(
        subject / "MNINonLinear/T1w_restore.2.nii.gz",
        np.arange(np.prod(shape), dtype=np.float32).reshape(shape),
    )
    fd_path = subject / "MNINonLinear/Results/rfMRI_REST1_LR/Movement_RelativeRMS.txt"
    fd_path.parent.mkdir(parents=True)
    np.savetxt(fd_path, np.linspace(0.0, 1.0, 1200))
    h0 = np.ones(shape, dtype=np.uint8)
    d0 = np.ones(shape, dtype=np.uint8)
    h0[0] = 0
    d0[-1] = 0
    h0_path = save(tmp_path / "h0_mask.nii.gz", h0)
    d0_path = save(tmp_path / "d0_mask.nii.gz", d0)
    monkeypatch.setattr(WORKFLOW, "DATA_ROOT", data_root)
    monkeypatch.setattr(WORKFLOW, "TEMPLATE", template_path)

    output = tmp_path / "resources"
    result = WORKFLOW.prepare(
        "151526",
        "rfMRI_REST1_LR",
        h0_path,
        d0_path,
        output,
    )
    assert result["status"] == "PASS", result["validation"]["errors"]
    shared = np.asarray(nib.load(output / "shared_brain_coverage_mask.nii.gz").dataobj)
    assert np.count_nonzero(shared[0]) == 0
    assert np.count_nonzero(shared[-1]) == 0
    manifest = json.loads((output / "resource_manifest.json").read_text())
    assert manifest["tissue_weights"].startswith("binary hard masks")
    assert manifest["voxel_counts"]["gm"] > 0
    assert manifest["voxel_counts"]["wm"] > 0
    assert manifest["voxel_counts"]["csf"] > 0

    resumed = WORKFLOW.prepare(
        "151526",
        "rfMRI_REST1_LR",
        h0_path,
        d0_path,
        output,
    )
    assert resumed["resume"] == "SKIPPED_VALID_IDENTICAL_OUTPUT"
