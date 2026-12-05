# Human Activity Recognition Using Wearable Sensor Data

A multiclass machine-learning project that classifies human physical activities from multivariate time-series signals collected using wearable sensors.

The task uses five-second sensor windows and predicts one of 12 activity classes. The notebook covers data inspection, sensor-value cleaning, statistical feature extraction, model comparison, and generation of a Kaggle-format prediction file.

## Project overview

Each recording contains:

- **250 time samples** collected at a nominal sampling rate of 50 Hz
- **23 sensor channels** from the chest, left ankle, and right lower arm
- **5,750 raw signal features** per window
- **12 target activity classes**

The activities are:

`arm_elevation`, `climbing_stairs`, `cycling`, `jogging`, `jump_front_back`, `knees_bending`, `lying`, `running`, `sitting`, `standing`, `waist_bends`, and `walking`.

## Repository structure

```text
human-activity-recognition-ml/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── activity_recognition.ipynb
├── reports/
│   └── figures/
├── submissions/
│   └── README.md
└── src/
    └── README.md
```

## Workflow

### 1. Data inspection and exploratory analysis

- Loaded the training, test, and sample-submission CSV files.
- Checked dataset dimensions and feature-name conventions.
- Verified the 5,750 sensor features, corresponding to 250 time points × 23 channels.
- Examined the 12-class distribution and data types.
- Inspected missing values, unusual string representations, and duplicate records.

### 2. Cleaning and preprocessing

- Removed exact duplicate training records.
- Stripped surrounding whitespace from sensor values.
- Converted decimal commas to decimal points.
- Replaced known invalid representations (`-`, `?`, `unknown`, and empty strings) with missing values.
- Treated `9999` as a suspected missing-value sentinel.
- Converted sensor columns to numeric values.

Missing-value imputation is performed within the scikit-learn model pipelines using a median imputer.

### 3. Statistical feature extraction

The raw data is reshaped into:

`(number_of_windows, 250_time_points, 23_channels)`

For each sensor channel, the notebook extracts nine statistical features:

1. Mean
2. Standard deviation
3. Minimum
4. Maximum
5. Median
6. 25th percentile (Q25)
7. 75th percentile (Q75)
8. Root mean square (RMS)
9. Mean absolute difference between consecutive samples

This reduces the representation from **5,750 raw features to 207 engineered features per window**.

### 4. Model training and comparison

The notebook uses five-fold stratified cross-validation with shuffling (`random_state=42`) and grid search for hyperparameter selection.

Models in the current notebook implementation:

- Logistic Regression
- Support Vector Machine (RBF kernel)
- Random Forest
- Extra Trees

The preprocessing and classifier steps are combined in scikit-learn pipelines. Median imputation and, where applicable, standardization are fitted within each cross-validation training fold.

### 5. Prediction generation

The selected model is fitted on the complete processed training set and used to predict the test set. The notebook creates `submission_final.csv` with the required `id` and `target` columns and performs basic checks on the generated file.

## Validation results

The saved notebook outputs report the following best five-fold cross-validation accuracies:

| Model | Best CV accuracy | CV standard deviation |
|---|---:|---:|
| Random Forest | 1.0000 | 0.0000 |
| Extra Trees | 1.0000 | 0.0000 |
| Logistic Regression | 0.9822 | 0.0100 |
| SVM (RBF) | 0.9436 | 0.0075 |

These are **cross-validation results on the supplied training set**, not Kaggle leaderboard scores. The notebook selects Random Forest from the displayed model comparison. Random Forest and Extra Trees both have the same reported cross-validation accuracy and standard deviation.

> **Validation limitation:** The project instructions state that training and test subjects are separated. Subject identifiers are not available in the supplied CSV files, so the notebook uses stratified random folds rather than subject-wise validation. The reported cross-validation scores therefore do not establish generalization to unseen subjects and may be optimistic. This limitation should be considered when interpreting the results.

No public or private Kaggle leaderboard score is claimed in this repository.

## Dataset

The course competition data is not included in this repository.

The notebook expects the following files:

- `train.csv`
- `test.csv`
- `sample_submission.csv`

The original notebook reads them from the Kaggle input directory:

```python
DATA_PATH = "/kaggle/input/competitions/iml-class-project/"
```

To run the notebook outside Kaggle, update `DATA_PATH` to the directory containing the three CSV files. Obtain the data only through the authorized course/Kaggle competition.

**Do not commit private competition data, hidden test labels, credentials, or files that you are not authorized to redistribute.**

## Setup

Python 3.10 or later is recommended.

1. Clone this repository:

   ```bash
   git clone https://github.com/<your-username>/human-activity-recognition-ml.git
   cd human-activity-recognition-ml
   ```

2. Create and activate a virtual environment (optional but recommended):

   ```bash
   python -m venv .venv
   ```

   On Windows:

   ```bash
   .venv\Scripts\activate
   ```

   On macOS/Linux:

   ```bash
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Open the notebook:

   ```bash
   jupyter notebook notebooks/activity_recognition.ipynb
   ```

5. Configure the dataset path in the notebook and run the cells.

## Dependencies

Main libraries:

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- scikit-learn
- Joblib
- Jupyter Notebook

See [`requirements.txt`](requirements.txt) for the package list.

## Output

The notebook generates:

- `submission_final.csv`

The CSV contains exactly two columns:

```csv
id,target
TE000001,walking
TE000002,standing
```

The labels above are illustrative only. Actual predictions are generated by running the notebook.

## Future improvements

- Use subject-wise validation if subject identifiers become available.
- Investigate time-domain and frequency-domain features.
- Evaluate class-wise precision, recall, and F1-score on a suitable validation split.
- Compare engineered statistical features with sequence-based models.
- Add reproducible experiment tracking and saved model artifacts where permitted.

## Acknowledgements

This work was completed as an individual course project for **CSL2010 – Introduction to Machine Learning** at IIT Jodhpur. The task and dataset were provided through the course competition.

## License

The original code and documentation in this repository are released under the MIT License. This license does not grant rights to third-party datasets, course handouts, competition materials, or other content that may have separate terms. See [`LICENSE`](LICENSE).
