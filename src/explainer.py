# src/explainer.py
import shap
import pandas as pd
import numpy as np

class ModelExplainer:
    def __init__(self, model, feature_names):
        self.model = model
        self.feature_names = feature_names
        # Initialize the explainer with the model
        # TreeExplainer is optimized for XGBoost
        self.explainer = shap.TreeExplainer(model)

    def explain(self, input_df: pd.DataFrame):
        """
        Returns the top 3 features contributing to the fraud probability.
        """
        # Calculate SHAP values for this specific instance
        shap_values = self.explainer.shap_values(input_df)
        
        # XGBoost binary classification shap_values might be a list or array
        # We need the values for the positive class (Fraud)
        if isinstance(shap_values, list):
            vals = shap_values[1] # Class 1
        else:
            vals = shap_values # sometimes it returns just array for binary
            
        # Get feature importance for this specific row
        # shap_values is (1, n_features), we flatten it
        vals = vals[0] if len(vals.shape) > 1 else vals
        
        # Create a dict of {feature: impact}
        impact = dict(zip(self.feature_names, vals))
        
        # Sort by absolute impact (magnitude matters most)
        sorted_impact = sorted(impact.items(), key=lambda x: abs(x[1]), reverse=True)
        
        # Return top 3 drivers
        top_factors = []
        for feature, value in sorted_impact[:3]:
            direction = "Increased Risk" if value > 0 else "Decreased Risk"
            top_factors.append({
                "feature": feature,
                "impact": f"{value:.4f}",
                "direction": direction
            })
            
        return top_factors