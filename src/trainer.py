# src/trainer.py
import joblib
import os
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from src.data_processor import DataProcessor
from src.evaluator import ModelEvaluator

class Trainer:
    def __init__(self, data_path, model_save_path="models/model.joblib"):
        self.dp = DataProcessor(data_path)
        self.evaluator = ModelEvaluator()
        self.model_save_path = model_save_path
        
        # Ensure models directory exists
        os.makedirs(os.path.dirname(self.model_save_path), exist_ok=True)

    def run(self):
        # 1. Load & Split
        df = self.dp.load_and_clean()
        X_train, X_test, y_train, y_test = self.dp.split_and_balance(df)

        # 2. Baseline: Logistic Regression
        # Good for explainability, sets a baseline performance
        print("\nTraining Logistic Regression (Baseline)...")
        lr_model = LogisticRegression(max_iter=1000)
        lr_model.fit(X_train, y_train)
        self.evaluator.evaluate(lr_model, X_test, y_test, "Logistic Regression")

        # 3. Champion: XGBoost
        # Handles non-linear relationships better
        print("\nTraining XGBoost...")
        xgb_model = XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        xgb_model.fit(X_train, y_train)
        
        # Evaluate XGBoost
        y_probs = self.evaluator.evaluate(xgb_model, X_test, y_test, "XGBoost")
        
        # 4. Threshold Tuning (The Interview Gold Line)
        best_thresh = self.evaluator.find_optimal_threshold(y_test, y_probs)

        # 5. Save the best model
        # We save a dictionary containing the model AND the optimal threshold
        # This ensures the API uses the tuned threshold, not just default 0.5
        print(f"\nSaving XGBoost model to {self.model_save_path}...")
        artifact = {
            "model": xgb_model,
            "threshold": best_thresh,
            "features": list(X_train.columns) # Save feature names for inference validation
        }
        joblib.dump(artifact, self.model_save_path)
        print("Training Complete.")

if __name__ == "__main__":
    # Adjust path if your csv is elsewhere
    trainer = Trainer(data_path="data/raw/Fraud.csv")
    trainer.run()