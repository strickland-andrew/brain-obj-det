"""Load and query the dataset manifest."""

import pandas as pd
from pathlib import Path

from brain_obj_det.data.paths import MANIFEST_PATH

REQUIRED_COLUMNS = {
    "relative_path",
    "filename",
    "task",
    "split",
    "tumor_label",
    "plane_label",
    "is_mask",
    "width",
    "height",
    "sha256",
}

def load_manifest(
        path: Path | str = MANIFEST_PATH,
) -> pd.DataFrame:
    """
    Load the BRISC2025 dataset manifest.

    Parameters
    ----------
    path : Path
        Location of the manifest CSV.

    Returns
    -------
    pd.DataFrame
        Dataset manifest.
    """
    path = Path(path)
    
    if not path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {path}"
        )

    manifest = pd.read_csv(path)

    validate_manifest_columns(manifest)

    return manifest


def validate_manifest_columns(
    manifest: pd.DataFrame,
) -> None:
    """
    Ensure the manifest contains all required columns.
    """

    missing = REQUIRED_COLUMNS - set(manifest.columns)

    if missing:
        raise ValueError(
            f"Missing manifest columns: {sorted(missing)}"
        )