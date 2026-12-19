# Brain Tumor Object Detection
This repo serves as the repo for my DSC-456 Independent Study: Advanced Computer Vision and Scientific Machine Learning project, conducted under Dr. Julie Butler at the University of Mount Union.
* The original dataset can be found [here](https://www.kaggle.com/datasets/briscdataset/brisc2025).
* The corresponding paper for the dataset can be found [here](https://www.nature.com/articles/s41597-026-06753-y)
## Project Overview
The goal of this project is to develop a pipeline for using object detection to pinpoint tumors.
- Initially train with brain tumors only
  - Tumor vs. No Tumor
  - Segmentation mask
- Transfer learning with tumors in other body locations

## Repo Structure
* Initial EDA for the dataset is found in `notebooks/01_EDA.ipynb`
  * Outputs from this are saved in `outputs/eda`

## Next Steps:
1. Build Data Pipeline
    * establish `src/brain-obj-det/data/` package for reusable data-handling code.
    * Keep raw BRISC2025 data unchanged and store generated files in data/processed/.
    * Add automated tests for data validation and preprocessing functions.
2. Address Data Leakage and Create New Splits
    * Investigate the duplicate images identified in `notebooks/01_EDA.ipynb` across original training/testing splits.
    * Create reproducible training, validation, and testing splits that keep duplicate images together.
    * Save splits so experiments can be consistent.
3. Implement Preprocessing
    * Develop reusable preprocessing functions for image resizing, normalization, and format conversion.
    * Preserve segmentation mask alignment when resizing or transforming images.
4. Develop Baseline Testing Models
    * Create PyTorch dataset and data-loading utils for classification task.
    * Establish a baseline model, beginning with a pretrained architecture such as ResNet18.
    * Evaluate performance using accuracy, precision, recall, F1-score, and a confusion matrix.
    * Examine per-class performance to identify potential weaknesses
5. Develop Baseline Segmentation Models
    * Create PyTorch dataset utilities that load MRI images alongside their corresponding segmentation masks.
    * Implement a baseline U-Net architecture.
    * Evaluate segmentation performance using Dice score and Intersection over Union (IoU).
    * Investigate how tumor size and class differences affect segmentation performance.
6. Evaluate and Improve
    * Compare model performance across experiments using consistent dataset splits and evaluation metrics.
    * Investigate misclassified images and poorly segmented tumors.
    * Experiment with preprocessing techniques, data augmentation, and model architectures.
    * Document experiment configurations, results, and limitations to support reproducibility.
7. Explore Future Applications
    * Once reliable brain tumor classification and segmentation baselines are established, investigate whether the resulting approaches can transfer to tumor detection in other anatomical regions.
    * Evaluate the additional data, preprocessing, and model adjustments required for potential transfer-learning applications.
