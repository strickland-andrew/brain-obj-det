import pandas as pd
import pytest

from brain_obj_det.data.manifest import (
    validate_manifest_columns,
)


def test_valid_manifest_columns():

    manifest = pd.DataFrame({
        "relative_path": [],
        "filename": [],
        "task": [],
        "split": [],
        "tumor_label": [],
        "plane_label": [],
        "is_mask": [],
        "width": [],
        "height": [],
        "sha256": [],
    })

    validate_manifest_columns(manifest)


def test_missing_manifest_columns():

    manifest = pd.DataFrame({
        "filename": [],
        "task": [],
    })

    with pytest.raises(ValueError):
        validate_manifest_columns(manifest)