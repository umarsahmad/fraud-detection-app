# 🛡️ Real-Time Fraud Detection System

A machine learning-powered API that detects fraudulent financial transactions in real-time. This system uses **XGBoost** for high-performance classification and **SHAP** values to provide explainable AI insights for compliance teams.

**[Live Demo Link Here]** *(Add your Render URL here once deployed)*

---

## 🚀 Business Impact & Strategy

In fraud detection, a "False Negative" (missing a fraud) is much more costly than a "False Positive" (flagging a legit user).

**The Strategy:**
> "We prioritized **Recall** to capture the maximum number of fraudulent transactions. However, to prevent user friction, we utilized **Precision-Recall Threshold Tuning** to find the optimal decision boundary, rather than using the default 0.5 probability cutoff."

---

## 🛠️ Tech Stack

* **Core:** Python 3.11, Pandas, NumPy
* **ML Engine:** XGBoost (Champion), Logistic Regression (Baseline)
* **Imbalance Handling:** SMOTE (Applied strictly to training data to prevent leakage)
* **Explainability:** SHAP (Shapley Additive exPlanations)
* **API Framework:** FastAPI
* **Deployment:** Docker, Render
* **Serialization:** Joblib

---

## 📂 Project Structure

```text
fraud-detection-system/
├── app/
│   ├── main.py             # FastAPI backend
│   └── templates/          # Simple HTML frontend for live interaction
├── data/
│   └── raw/                # Raw CSV data (PaySim)
├── models/
│   └── model.joblib        # Trained XGBoost pipeline + Optimal Threshold
├── src/
│   ├── data_processor.py   # Cleaning & SMOTE application
│   ├── feature_engineer.py # Domain-specific feature creation
│   ├── trainer.py          # Training loop & Evaluation
│   └── explainer.py        # SHAP logic for "Why is this fraud?"
├── Dockerfile              # Container configuration
└── requirements.txt        # Dependencies