"""Centralize dataset and project paths for use in other Python scripts."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_ROOT = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_ROOT / "raw"
PROCESSED_DATA_DIR = DATA_ROOT / "processed"

DATASET_ROOT = RAW_DATA_DIR / "brisc2025"

CLASSIFICATION_DIR = DATASET_ROOT / "classification_task"
SEGMENTATION_DIR = DATASET_ROOT / "segmentation_task"
MANIFEST_PATH = DATASET_ROOT / "manifest.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs"