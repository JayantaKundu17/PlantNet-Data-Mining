# PlantNet – Agricultural Image Data Mining

An end-to-end Data Mining project focused on agricultural plant image analysis, feature extraction, data preprocessing, correlation analysis, and machine learning-based classification.

## Visuals

<img width="2160" height="1800" alt="correlation_heatmap" src="https://github.com/user-attachments/assets/4ddd71ee-1359-4507-bcf1-c36e619ebf73" />
<img width="1152" height="864" alt="knn_confusion_matrix" src="https://github.com/user-attachments/assets/75b537f1-35d4-4cdb-8897-5a4bc8c774fb" />
<img width="1152" height="864" alt="gaussian_nb_confusion_matrix" src="https://github.com/user-attachments/assets/4eaf72df-8c4e-470a-9e90-a42b31463c1a" />
<img width="1152" height="864" alt="decision_tree_confusion_matrix" src="https://github.com/user-attachments/assets/5ff93c7d-d62f-4f4e-9145-22434f97371f" />


## Overview

PlantNet is an image-based agricultural data mining project that explores the application of machine learning techniques to identify and classify plant images.

The project implements a structured data mining pipeline, starting from dataset exploration and image cleaning to feature extraction, preprocessing, classification, and model evaluation.

The dataset consists of images from six plant categories:

- Black Pepper
- Cinnamon
- Cloves
- Ginger
- Tamarind
- Turmeric

## Project Objectives

- Analyze and understand the agricultural image dataset.
- Identify and clean unsuitable or corrupted images.
- Extract meaningful features from plant images.
- Perform data preprocessing and feature normalization.
- Analyze feature relationships using correlation analysis.
- Build and evaluate machine learning classification models.
- Compare model performance using appropriate evaluation metrics.

## Project Workflow

### 1. Dataset Analysis
- Explore the dataset structure and image distribution.
- Analyze the number of images across different plant categories.
- Generate dataset summaries and inventory reports.

### 2. Image Cleaning and Feature Extraction
- Identify and remove unsuitable images.
- Process and clean the image dataset.
- Extract relevant image features.
- Generate structured feature datasets for subsequent analysis.

### 3. Data Preprocessing and Correlation Analysis
- Analyze relationships between extracted features.
- Generate correlation matrices and heatmaps.
- Identify redundant or highly correlated features.
- Prepare normalized and preprocessed feature data.

### 4. Machine Learning Classification
Implement and evaluate the following classification algorithms:

- Decision Tree
- Gaussian Naive Bayes
- K-Nearest Neighbors (KNN)

Model optimization and evaluation include:
- Grid Search for hyperparameter tuning.
- Confusion Matrix analysis.
- Precision, Recall and F1-score.
- Accuracy comparison.

## Technologies Used

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **Image Processing:** OpenCV
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Development Environment:** Jupyter Notebook / Python

## Repository Structure

```text
PlantNet-Data-Mining/
│
├── common.py
├── README.md
├── requirements.txt
│
├── data/
│   ├── cleaned/
│   ├── extracted_features.csv
│   └── preprocessed_features.csv
│
├── outputs/
│   ├── cleaning_manifest.csv
│   ├── correlation_heatmap.png
│   ├── dataset_inventory.csv
│   ├── dataset_summary.json
│   └── preprocessing_summary.json
│
├── task1/
│   └── dataset_analysis.py
│
├── task2/
│   ├── feature_extraction.py
│   └── image_cleaning.py
│
├── task3/
│   └── correlation_analysis.py
│
├── task4/
│   └── classification.py
│
└── results/
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/JayantaKundu17/PlantNet-Data-Mining.git
```

### 2. Navigate to the project directory

```bash
cd PlantNet-Data-Mining
```

### 3. Create a virtual environment

```bash
python3 -m venv venv
```

### 4. Activate the environment

**macOS / Linux**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## Execution

Run the individual task scripts in sequence:

```bash
python task1/dataset_analysis.py
python task2/image_cleaning.py
python task2/feature_extraction.py
python task3/correlation_analysis.py
python task4/classification.py
```

Ensure that the required dataset and input files are available before execution.

## Results and Evaluation

The project generates:

- Dataset analysis reports.
- Cleaned image datasets.
- Extracted and preprocessed feature CSV files.
- Feature correlation heatmaps.
- Classification evaluation reports.
- Confusion matrices for model assessment.

The classification models are evaluated using accuracy, precision, recall and F1-score to assess their performance.

## Future Scope

- Experiment with deep learning architectures such as CNNs.
- Explore larger and more diverse agricultural datasets.
- Improve classification performance through feature selection and model optimization.
- Develop a user-friendly plant identification application.

## Author

**Jayanta Kundu**

GitHub: [@JayantaKundu17](https://github.com/JayantaKundu17)

---

*An academic Data Mining project exploring image processing, feature engineering and machine learning techniques for agricultural image classification.*
