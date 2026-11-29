# 🛡️ CyberGuard
### AI-Powered Cyber Threat Detection and Intelligent Security System

CyberGuard is a machine-learning-based network threat detection system designed to classify network traffic flows as **Benign** or **Infiltration**. It combines a trained Random Forest classification pipeline, a FastAPI backend, PostgreSQL persistence, and a browser-based security operations dashboard.

The project demonstrates an end-to-end machine learning workflow, from dataset analysis and model evaluation to API-based inference, database storage, security monitoring, and visualization.

**Implementation note:** The current implementation uses a supervised machine-learning approach based on a Random Forest classification pipeline. Deep-learning-based detection is part of the broader project scope and potential future development, but is not currently implemented in the active prediction workflow.


<p align="center">
  <a href="#-application-screenshots">Screenshots</a> •
  <a href="#-system-architecture">Architecture</a> •
  <a href="#-technology-stack">Technology Stack</a> •
  <a href="#-installation-and-setup">Installation</a> •
  <a href="#-api-endpoints">API</a>
</p>


---

## 📌 Project Overview

Traditional signature-based security systems can struggle to identify unfamiliar or evolving network threats. CyberGuard explores how machine learning can help classify network-flow data and support security monitoring.

The system accepts extracted network-flow features, processes them using a trained machine learning pipeline, generates a classification, and stores the result in PostgreSQL for dashboard analysis.

**Important:** CyberGuard currently performs inference on submitted network-flow feature data. It does not capture live packets directly from a network interface.

## 📸 Application Screenshots

The following screenshots demonstrate the actual CyberGuard application and its main capabilities.

### 1. Security Overview

The main dashboard provides a summary of stored predictions, benign traffic, infiltration classifications, security alerts, and severity statistics.

![CyberGuard Security Dashboard](docs/screenshots/dashboard.png)

### 2. Traffic Analytics

Interactive charts visualize classification distribution, recorded alert severity, prediction timelines, and infiltration score distribution.

![CyberGuard Traffic Analytics](docs/screenshots/analytics.png)

### 3. Prediction Results

The prediction interface accepts a network-flow feature payload and displays the model's classification, scores, alert status, severity, and decision threshold.

![CyberGuard Prediction Results](docs/screenshots/prediction.png)

### 4. Prediction History

The history page displays stored prediction records, classification scores, alert statuses, model information, and timestamps. It also supports searching and filtering records.

![CyberGuard Prediction History](docs/screenshots/prediction-history.png)

### 5. Model Performance and Explainability

The model information page presents historical evaluation metrics, the confusion matrix, and validation-based threshold selection.

![CyberGuard Model Performance](docs/screenshots/model-performance.png)

---

## ✨ Key Features

### 1. AI-Based Threat Detection
- Random Forest classification model.
- Classification of network flows into Benign and Infiltration.
- 78 expected numerical input features.
- Configurable infiltration decision threshold.
- Benign and infiltration score output.

### 2. Security Operations Dashboard
- Security overview with prediction statistics.
- Threat monitoring interface.
- Prediction history with filtering and pagination.
- Security alerts and severity classification.
- Traffic analytics with interactive charts.
- Manual network-flow prediction interface.
- Model information and performance metrics.
- API, database, and model health information.

### 3. Backend and Database
- FastAPI REST API.
- PostgreSQL database integration.
- SQLAlchemy ORM.
- Persistent prediction history.
- Dashboard statistics derived from stored predictions.
- Database connectivity checks.

### 4. Security and Reliability
- Strict request validation using Pydantic.
- CORS origin restrictions.
- HTTP security headers.
- API rate limiting.
- Safe API error responses.
- Environment-based configuration.
- Database rollback and connection cleanup.
- Automated API and database reliability tests.

### 5. Model Explainability and Analysis
- Feature importance analysis.
- SHAP-based model explainability.
- Chronological model evaluation.
- Threshold selection and comparison.
- Confusion matrix and classification metrics.

---

## 🧰 Technology Stack

| Component | Technologies |
|---|---|
| Programming language | Python 3.12 |
| Frontend | HTML5, CSS3, JavaScript |
| Charts | Chart.js |
| Backend | FastAPI, Uvicorn |
| Database | PostgreSQL |
| ORM | SQLAlchemy |
| Data processing | NumPy, Pandas |
| Machine learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Model persistence | Joblib |
| Validation | Pydantic |
| Testing | Pytest, HTTPX |
| Version control | Git, GitHub |

---

## 🏗️ System Architecture

```text
                 USER
                  |
                  v
       HTML + CSS + JavaScript
          CyberGuard Dashboard
                  |
                  | HTTP / JSON
                  v
           FastAPI Backend
                  |
          Request Validation
                  |
                  v
       Random Forest Pipeline
          (78 Features)
                  |
          Prediction Scores
                  |
                  v
       Threshold-Based Decision
                  |
          +-------+-------+
          |               |
          v               v
       Benign          Infiltration
       NORMAL             ALERT
          |               |
          +-------+-------+
                  |
                  v
             PostgreSQL
                  |
                  v
       Prediction History & Stats
                  |
                  v
        Dashboard & Analytics
```

The machine learning training and evaluation scripts are maintained separately under the `ml/` directory.

---

## 🧠 Machine Learning Model

### Dataset

The project uses the **CSE-CIC-IDS2018** network intrusion detection dataset.

The current model is trained for two classes:

- `Benign`
- `Infilteration` (the source dataset's original label spelling; displayed as Infiltration in the application)

### Dataset Preparation

| Parameter | Value |
|---|---:|
| Cleaned records | 331,027 |
| Benign records | 237,987 |
| Infiltration records | 93,040 |
| Input features | 78 |
| Duplicate records removed | 73 |
| Dataset period | 1 March 2018 |

A chronological 60/20/20 split was used for training, validation, and testing.

### Active Model

- Algorithm: Random Forest Classifier
- Preprocessing: Median imputation and variance filtering
- Model persistence: Joblib
- Decision threshold: 0.65
- Input features: 78

### Historical Test Results

The following results are from the chronological test evaluation at the selected threshold of 0.65.

| Metric | Result |
|---|---:|
| Accuracy | 88.88% |
| Precision | 73.26% |
| Recall | 49.67% |
| F1-score | 59.20% |
| ROC-AUC | 0.7999 |
| False Positive Rate | 3.52% |
| False Negative Rate | 50.33% |

**Evaluation note:** Although the model achieves 88.88% accuracy, its 49.67% recall means it misses approximately half of the infiltration records in the test set. This is an important limitation and indicates that the current model requires further improvement before any production security deployment.

The evaluation uses traffic from a single day. It does not establish generalization to other days, networks, or environments.

---

## 📁 Project Structure

```text
CyberGuard/
│
├── backend/
│   ├── __init__.py
│   ├── config.py
│   ├── database.py
│   ├── main.py
│   └── models/
│       └── prediction.py
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
│
├── ml/
│   ├── prepare_chronological_data.py
│   ├── train_chronological_models.py
│   ├── preprocessing.py
│   ├── evaluate.py
│   ├── compare_models.py
│   ├── feature_importance.py
│   ├── shap_analysis.py
│   └── ... other ML analysis and training scripts
│
├── dataset/                         # Excluded from GitHub
│   ├── raw/
│   │   └── Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv
│   └── processed/
│       ├── chronological_dataset.csv
│       └── cleaned_thursday_2018_03_01.csv
│
├── trained_models/                  # Excluded from GitHub
│   ├── random_forest_chronological.joblib
│   └── ... other trained model artifacts
│
├── reports/
│   ├── chronological_model_comparison.csv
│   ├── random_forest_chronological_cm.png
│   ├── random_forest_feature_importance.png
│   ├── random_forest_shap_summary.png
│   └── ... other evaluation reports
│
├── tests/
│   ├── test_api.py
│   └── test_database_reliability.py
│
├── docs/
│   ├── screenshots/
│   │   ├── dashboard.png
│   │   ├── analytics.png
│   │   ├── prediction.png
│   │   ├── prediction-history.png
│   │   └── model-performance.png
│   └── social-preview.png
│
├── examples/
│   ├── benign_flow.json
│   ├── infiltration_flow.json
│   ├── api_test_payload.json
│   └── additional_infiltration_flow.json
│
├── .env.example
├── .gitignore
├── create_tables.py
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

**Examples:** Contains sample network-flow JSON payloads for benign
and infiltration prediction demonstrations and API testing.

**Note:** The raw dataset, processed datasets, and trained model files are excluded from the public repository because of their size. They must be obtained or generated locally before running the complete application.

---

## ⚙️ Installation and Setup

### Prerequisites

Install the following:

- Python 3.12
- PostgreSQL
- Git
- Visual Studio Code
- VS Code Live Server extension

### 1. Clone the repository

```bash
git clone https://github.com/shahrahul-ui/CyberGuard.git
cd CyberGuard
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

To install the package versions captured from the development environment:

```powershell
python -m pip install -r requirements-lock.txt
```

Alternatively, install the direct project dependencies:

```powershell
python -m pip install -r requirements.txt
```

Use one installation method, not both consecutively.

### 4. Configure PostgreSQL

Start PostgreSQL and create a database named `cyberguard_db`.

Using pgAdmin Query Tool or the PostgreSQL command line, execute:

```sql
CREATE DATABASE cyberguard_db;
```

### 5. Configure environment variables

Create a `.env` file in the project root:

```powershell
Copy-Item .env.example .env
```

Update the database connection details in `.env`:

```dotenv
DATABASE_URL=postgresql://YOUR_USERNAME:YOUR_PASSWORD@localhost:5432/cyberguard_db

MODEL_PATH=trained_models/random_forest_chronological.joblib
MODEL_THRESHOLD=0.65
MODEL_NAME=Random Forest

ALLOWED_ORIGINS=http://127.0.0.1:5500,http://localhost:5500

LOG_LEVEL=INFO

DB_POOL_SIZE=5
DB_MAX_OVERFLOW=10
DB_POOL_RECYCLE=1800
```

Replace `YOUR_USERNAME` and `YOUR_PASSWORD` with your PostgreSQL credentials.

**Security:** Never commit your actual `.env` file, database password, or other secrets to GitHub.

### 6. Obtain the dataset

Download the required CIC-IDS-2018 processed flow CSV:

`Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv`

Place it at the following location:

```text
dataset/
└── raw/
    └── Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv
```

The dataset is not included in this repository and must be obtained separately.

### 7. Prepare the chronological dataset

From the project root, execute:

```powershell
python ml/prepare_chronological_data.py
```

This script cleans the raw CSV, processes timestamps and labels, converts numeric features, and generates:

```text
dataset/processed/
└── chronological_dataset.csv
```

Wait for the script to finish successfully before proceeding.

### 8. Train the machine learning models

Run:

```powershell
python ml/train_chronological_models.py
```

This script trains the chronological Random Forest and XGBoost models and generates model artifacts and evaluation reports.

The primary model used by the CyberGuard backend is:

```text
trained_models/
└── random_forest_chronological.joblib
```

The backend expects the compatible fitted preprocessing pipeline and feature information in this model artifact.

**Note:** Training both models may take time depending on your hardware. The generated model artifacts and reports are saved locally and are not automatically uploaded to GitHub.

### 9. Initialize database tables

From the project root, run:

```powershell
python create_tables.py
```

Ensure PostgreSQL is running and the database connection is configured correctly.

### 10. Start the FastAPI backend

```powershell
uvicorn backend.main:app --reload
```

Backend:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### 11. Start the frontend

1. Open the `frontend` folder in VS Code.
2. Open `index.html`.
3. Right-click and select **Open with Live Server**.

Frontend:

`http://127.0.0.1:5500`

Make sure the backend is running before using dashboard features that require API data.

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome and status |
| GET | `/health` | Model and application health |
| GET | `/health/database` | Database connectivity |
| POST | `/predict` | Classify a network-flow payload |
| GET | `/predictions` | Retrieve prediction history |
| GET | `/dashboard/stats` | Retrieve dashboard statistics |

### Example prediction request

The request must contain exactly 78 expected model features.

```json
{
  "features": {
    "feature_1": 10.5,
    "feature_2": 20.0
  }
}
```

The feature names above are illustrative placeholders, not a valid model request. Use the actual feature names and values generated for the trained model.

### Example response

```json
{
  "success": true,
  "prediction_id": 1,
  "prediction": "Benign",
  "alert_status": "NORMAL",
  "severity": "NONE",
  "probability": {
    "benign": 65.5,
    "infiltration": 34.5
  },
  "threshold": 0.65,
  "model": "Random Forest"
}
```

The response values are illustrative, not a measured prediction.

---

## 🧪 Testing

CyberGuard includes automated API and database reliability tests.

### Run the complete test suite

```powershell
python -m pytest -v
```

**Latest verification results:**

| Environment | Tests | Warnings |
|---|---:|---:|
| Original development environment | 32 passed | 1 |
| Fresh isolated environment | 32 passed | 0 |

### Check dependency consistency

```powershell
python -m pip check
```

Expected result:

```text
No broken requirements found.
```

### Optional dependency vulnerability audit

Install and run `pip-audit`:

```powershell
python -m pip install pip-audit
pip-audit
```

Review the reported vulnerabilities and affected package versions before deployment.

**Note:** Passing automated tests and dependency checks does not guarantee that the application is free from security vulnerabilities.

---

## 🔐 Security Considerations

CyberGuard includes several baseline security controls:

- Strict validation of model input features.
- Rejection of unexpected and invalid feature values.
- Restricted CORS origins.
- Browser security response headers.
- Per-IP, in-memory API rate limiting.
- Environment-based configuration.
- Safe database transaction rollback.
- Database connection health checks.
- Dependency vulnerability auditing.

The current rate limiter uses in-memory storage and is intended for a single-process development environment. A multi-worker production deployment would require shared rate-limit storage and additional infrastructure controls.

CyberGuard does not currently implement user authentication or authorization. It should not be exposed as a public production security service without further hardening.

---

## ⚠️ Current Limitations

1. The active model supports only Benign and Infiltration classifications.
2. It expects extracted network-flow features rather than raw packets.
3. The model was evaluated using a single day's dataset.
4. Its test recall is limited to 49.67% at the selected threshold.
5. Model probability scores should not be interpreted as guaranteed or calibrated attack probabilities.
6. The dashboard's monitoring feed checks stored prediction records; it is not a live packet-capture engine.
7. The trained model and dataset are not included in the Git repository.
8. The application is a research and academic project, not a replacement for a production IDS or professional SOC platform.

---

## 🚀 Future Improvements

- Integrate live network packet capture and flow extraction.
- Evaluate using additional days and independent network datasets.
- Improve infiltration recall and reduce false negatives.
- Investigate additional classification algorithms and ensemble methods.
- Add authentication and role-based access control.
- Introduce Redis-backed distributed rate limiting.
- Add automated model retraining and version management.
- Improve alert correlation and incident investigation.
- Explore deployment using Docker and cloud infrastructure.

---

## 🎓 Project Information

**Project:** AI-Powered Cyber Threat Detection and Intelligent Security System Using Machine Learning and Deep Learning

**Project Name:** CyberGuard

**Domain:** Cybersecurity, Artificial Intelligence, Machine Learning

**Repository:** [https://github.com/shahrahul-ui/CyberGuard](https://github.com/shahrahul-ui/CyberGuard)

**Developer:** Rahul Shah

---

## 📜 Disclaimer

CyberGuard is developed for academic, educational, and research purposes. Its machine learning predictions are experimental and should not be treated as definitive evidence of malicious activity. Do not use the current implementation as the sole basis for real-world security decisions.

---

**Built with Python, Machine Learning, FastAPI, PostgreSQL, and JavaScript.**
