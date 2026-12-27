# Fruit Ripeness Classifier (Strawberry and Avocado)

Deep learning project for CS455L (NASTP). A lightweight image classifier that predicts the ripeness stage of a strawberry or an avocado, with a Grad-CAM explanation.

**Live demo:** TODO: paste the Hugging Face Space link here

## Problem
Manual colour grading of fruit ripeness is subjective and inconsistent, and post-harvest losses are large. We classify a close-up fruit photo into one of 8 classes (2 fruits × 4 ripeness stages: unripe, partially ripe, ripe, rotten) with a model small enough for a phone or a low-cost device.

## Dataset
- Kamat et al., *Comprehensive dataset on ripening stages of strawberries and avocados: from unripe to rotten*, Data in Brief, 2025. Download: https://data.mendeley.com/datasets/zysvgmxcyz/1
- 758 images (756 after removing 2 duplicates), 920 labelled fruits in YOLO format; each fruit is cropped and classified. 8 classes, imbalanced (48 to 260 per class).
- Split by image (70/15/15, seed 42): 645 train / 147 validation / 128 test crops.
- Licence: TODO: copy the licence from the Mendeley page. The dataset is not stored in this repo.

## Method
- Baseline (Week 2): simple 3-block CNN (PyTorch) and classical models on colour features (`notebooks/01_eda_baseline.ipynb`).
- Proposed (Week 3, TensorFlow/Keras Sequential): small CNN or MobileNetV2 transfer learning, chosen by Optuna on validation F1; augmentation, dropout, label smoothing, class weights, AdamW/Adam with LR scheduler and early stopping; 3 seeds; ablation; Grad-CAM (`notebooks/02_proposed_model.ipynb`). The selected configuration is saved in `results/final_config.json`.

## Results
Baseline (Week 2, test set): accuracy 0.820, macro-F1 0.808 (`results/baseline_results.csv`).
Proposed model (mean ± std over seeds 1, 2, 3): TODO: paste the table from `results/main_results.csv` after running notebook 02, plus the ablation figure.

## How to run
```bash
pip install -r app/requirements.txt
cd app
python app.py              # opens the app at http://127.0.0.1:7860
python test_local.py path/to/folder_with_5_new_photos
```
To retrain: place the dataset folder next to `notebooks/02_proposed_model.ipynb` and run all cells. Copy the produced `best_model.keras` into `app/`.

## Project layout
```
app/        app.py, best_model.keras, class_names.json, requirements.txt, README.md (Hugging Face Space)
notebooks/  01_eda_baseline.ipynb, 02_proposed_model.ipynb
results/    tables and figures from the notebooks
```

## Team
TODO: names, roll numbers and who did what.

## References
[1] P. Kamat et al., "Multi-class fruit ripeness detection using YOLO and SSD object detection models," Discover Appl. Sci., vol. 7, art. 931, 2025.
[2] P. Kamat et al., "Comprehensive dataset on ripening stages of strawberries and avocados," Data Brief, vol. 60, 111663, 2025.
[3] M. Sandler et al., "MobileNetV2: Inverted residuals and linear bottlenecks," in Proc. CVPR, 2018.
****
