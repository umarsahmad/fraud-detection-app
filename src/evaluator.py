# src/evaluator.py
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_curve

class ModelEvaluator:
    def __init__(self):
        pass

    def evaluate(self, model, X_test, y_test, model_name="Model"):
        """
        Standard evaluation for 0.5 threshold.
        """
        print(f"\n--- {model_name} Evaluation ---")
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")
        return y_prob

    def find_optimal_threshold(self, y_test, y_probs):
        """
        The 'Gold Line' Function:
        Finds the threshold that maximizes F1-Score (Harmonic mean of Precision & Recall).
        """
        precision, recall, thresholds = precision_recall_curve(y_test, y_probs)
        
        # Calculate F1 score for each threshold
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
        
        # Find the index of the best F1 score
        best_idx = np.argmax(f1_scores)
        best_threshold = thresholds[best_idx]
        best_f1 = f1_scores[best_idx]
        
        print(f"\n[Threshold Tuning] Best Threshold: {best_threshold:.4f}")
        print(f"[Threshold Tuning] Best F1-Score: {best_f1:.4f}")
        
        return best_threshold