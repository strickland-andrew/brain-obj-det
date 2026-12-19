"""Tests for manifest loading and validation."""

import pandas as pd
import pytest

from brain_obj_det.data.manifest import (
    load_manifest,
    validate_manifest_columns,
    REQUIRED_COLUMNS,
)


@pytest.fixture
def valid_manifest():
    """Create a valid sample manifest."""

    return pd.DataFrame({
        "relative_path": [
            "classification_task/train/glioma/image1.jpg",
            "classification_task/train/meningioma/image2.jpg",
        ],
        "filename": [
            "image1.jpg",
            "image2.jpg",
        ],
        "task": [
            "classification",
            "classification",
        ],
        "split": [
            "train",
            "train",
        ],
        "tumor_label": [
            "glioma",
            "meningioma",
        ],
        "plane_label": [
            "axial",
            "coronal",
        ],
        "is_mask": [
            False,
            False,
        ],
        "width": [
            256,
            256,
        ],
        "height": [
            256,
            256,
        ],
        "sha256": [
            "abc123",
            "def456",
        ],
    })


def test_valid_manifest_columns(valid_manifest):
    """A manifest with all required columns should pass."""

    validate_manifest_columns(valid_manifest)


def test_missing_manifest_columns():
    """A manifest missing required columns should fail."""

    manifest = pd.DataFrame({
        "filename": [],
        "task": [],
    })

    with pytest.raises(ValueError, match="Missing manifest columns"):
        validate_manifest_columns(manifest)


def test_load_valid_manifest(tmp_path, valid_manifest):
    """A valid CSV should load successfully."""

    manifest_path = tmp_path / "manifest.csv"

    valid_manifest.to_csv(manifest_path, index=False)

    loaded_manifest = load_manifest(manifest_path)

    pd.testing.assert_frame_equal(
        loaded_manifest,
        valid_manifest,
    )


def test_load_manifest_file_not_found(tmp_path):
    """Loading a nonexistent manifest should raise FileNotFoundError."""

    manifest_path = tmp_path / "missing_manifest.csv"

    with pytest.raises(FileNotFoundError, match="Manifest not found"):
        load_manifest(manifest_path)


def test_load_manifest_invalid_columns(tmp_path):
    """A CSV missing required columns should raise ValueError."""

    manifest_path = tmp_path / "invalid_manifest.csv"

    invalid_manifest = pd.DataFrame({
        "filename": ["image1.jpg"],
        "task": ["classification"],
    })

    invalid_manifest.to_csv(manifest_path, index=False)

    with pytest.raises(ValueError, match="Missing manifest columns"):
        load_manifest(manifest_path)


def test_required_columns_are_defined():
    """Ensure the required-column definition is populated."""

    assert REQUIRED_COLUMNS
    assert "relative_path" in REQUIRED_COLUMNS
    assert "filename" in REQUIRED_COLUMNS
    assert "sha256" in REQUIRED_COLUMNS