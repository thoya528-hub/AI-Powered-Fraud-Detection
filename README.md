# AI-Powered Fraud Detection System

## Project Overview

An end-to-end Machine Learning project that detects potentially fraudulent credit card transactions using classification algorithms. The trained model is deployed through a FastAPI application to provide real-time fraud predictions.

## Business Problem

Credit card fraud causes financial losses and affects customer trust. The objective of this project is to identify suspicious transactions while reducing false alarms and detecting as many fraudulent transactions as possible.

## Dataset

- Dataset: Credit Card Fraud Detection
- Original records: 284,807
- Records after duplicate removal: 283,726
- Features: 30
- Target column: `Class`
- `0`: Genuine transaction
- `1`: Fraudulent transaction

The dataset is highly imbalanced, with fraudulent transactions representing approximately 0.167% of the cleaned data.

## Data Preprocessing

- Checked missing values and duplicate records.
- Removed 1,081 duplicate rows.
- Separated independent features and target variable.
- Performed stratified 80:20 train-test splitting.
- Preserved the original class distribution.

## Machine Learning Models

The following models were trained and evaluated:

1. Logistic Regression
2. Random Forest Classifier
3. XGBoost Classifier

Random Forest achieved the strongest baseline F1-score among the three models.

## Model Optimization

- Applied Stratified Cross-Validation.
- Used RandomizedSearchCV for hyperparameter tuning.
- Optimized the model using the F1-score.
- Saved the tuned Random Forest model using Joblib.

Best cross-validation F1-score: approximately 0.8493.

## Model Evaluation

Tuned Random Forest test results:

| Metric | Fraud Class |
|---|---:|
| Precision | 95.83% |
| Recall | 72.63% |
| F1-score | 82.63% |

The model's precision and recall reflect the trade-off between false fraud alerts and missed fraudulent transactions.

## Model Explainability

Used SHAP (SHapley Additive exPlanations) to understand feature contributions to model predictions.

Generated:
- SHAP feature importance plot
- SHAP beeswarm plot
- Individual transaction waterfall explanation

## API Deployment

Developed a REST API using FastAPI.

### Available Endpoints

- `GET /` – Checks whether the API is running.
- `POST /predict` – Accepts transaction features and returns a fraud prediction and fraud probability.

Swagger documentation is available at:

`http://127.0.0.1:8000/docs`

### Example API Response

```json
{
  "prediction": "Fraudulent",
  "fraud_probability": 0.8698
}
```

## API Testing

Successfully tested both transaction types:

- Actual fraud transaction: predicted Fraudulent, with 86.98% fraud probability.
- Actual genuine transaction: predicted Genuine, with fraud probability rounded to 0.00%.

Both requests returned HTTP 200.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Joblib
- FastAPI
- Uvicorn
- Jupyter Notebook

## Project Structure

```text
AI-Powered-Fraud-Detection/
│
├── data/
│   ├── creditcard.csv
│   └── creditcard_cleaned.csv
│
├── models/
│   └── best_fraud_detection_model.pkl
│
├── notebooks/
│   └── 01_data_understanding.ipynb
│
├── reports/
│   ├── shap_feature_importance.png
│   ├── model_evaluation_report.csv
│   └── confusion_matrix.csv
│
├── src/
│   └── app.py
│
└── README.md
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AI-Powered-Fraud-Detection
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost shap joblib fastapi uvicorn jupyter
```

### 4. Start the API

```bash
uvicorn src.app:app --reload
```

### 5. Open Swagger documentation

Visit:

`http://127.0.0.1:8000/docs`

## Limitations

- Dataset features V1–V28 are anonymised PCA-transformed variables.
- The dataset is highly imbalanced.
- Model performance on this dataset does not guarantee performance on new real-world transactions.
- Further validation, monitoring, and threshold optimisation would be required before production deployment.

## Future Improvements

- Build an interactive Streamlit dashboard.
- Add transaction monitoring and logging.
- Improve model threshold selection.
- Add automated model monitoring and drift detection.
- Deploy the API to a cloud platform.

## Author

Thoyajakshi R

AI/ML and Machine Learning Project

## Results and Visualisations

### SHAP Feature Importance

The SHAP analysis helps explain which features contribute most to fraud predictions.

![SHAP Feature Importance](reports/shap_feature_importance.png)

### Random Forest Confusion Matrix

The confusion matrix shows the model's classification performance on the test dataset.

![Random Forest Confusion Matrix](reports/confusion_matrix.png)

### FastAPI Prediction Results

**Fraudulent Transaction Prediction**

![Fraud Prediction](reports/api_screenshot/fraud_prediction.png)

**Genuine Transaction Prediction**

![Genuine Prediction](reports/api_screenshot/genuine_prediction.png)