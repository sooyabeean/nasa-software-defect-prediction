# NASA Software Defect Prediction (Supervised ML)

An end-to-end machine learning classification pipeline built on **NASA's PROMISE `jm1` dataset** (10,885 C/C++ software modules) to predict hidden code defects prior to QA testing using McCabe and Halstead static code complexity metrics.

## Key Engineering Highlights
* **Domain Feature Engineering:** Created custom code-quality ratios (`complexity_density`, `comment_ratio`, `effort_per_line`). Notably, **`complexity_density` ranked as the #4 most important predictor** overall.
* **Leak-Free Preprocessing:** Performed stratified 80/20 train-test splitting prior to median imputation (`SimpleImputer`), skewness log-transformation (`np.log1p`), and feature scaling (`StandardScaler`).
* **Imbalance Handling & Tuning:** Evaluated SMOTE oversampling vs. balanced class weights across 5 algorithms and tuned `RandomForestClassifier` via 5-fold `GridSearchCV`.
* **Business-Aligned Threshold Optimization:** Tuned the decision threshold from `0.50` to **`0.35`** to prioritize catching software defects (minimizing False Negatives), boosting **minority-class Recall from 45.4% to 67.7%** (`0.74 ROC-AUC`).

## Evaluation Dashboard
![Evaluation Dashboard](models/evaluation_dashboard.png)

## Project Structure
```text
├── data/                  # NASA PROMISE jm1.csv dataset
├── notebooks/             # Step-by-step Jupyter Notebook with EDA, modeling & tuning
├── models/                # Serialized Random Forest model (.joblib), scalers & dashboard plot
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_software_defect_prediction.ipynb
```
