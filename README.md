# Team 11 Data Mining Assignment

This directory reconstructs the deleted implementation for the six working
classes documented in `DataMining_Team11_Assignment_Plan.md`.

## Reproducible workflow

Run these commands from this directory:

```powershell
python task1\dataset_analysis.py
python task2\image_cleaning.py
python task2\feature_extraction.py
python task3\correlation_analysis.py
python task4\classification.py
```

The scripts use paths relative to `i`, so the original dataset is read from
`..\dataset\Raw\Raw`. Generated files are kept under `data`, `outputs`, and
`task4\results`.

Tamarind is used as the professor-approved replacement for Cardamom, which is
not present in the source dataset.
