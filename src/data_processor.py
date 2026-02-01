# src/data_processor.py
import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from src.feature_engineer import FeatureEngineer

class DataProcessor:
    def __init__(self, file_path):
        self.file_path = file_path
        self.fe = FeatureEngineer()

    def load_and_clean(self):
        print(f"Loading data from {self.file_path}...")
        # Loading only a sample if your RAM is low, or full if you have 8GB+ RAM
        # df = pd.read_csv(self.file_path, nrows=1000000) # Uncomment to test with 1 million rows first
        df = pd.read_csv(self.file_path)
        
        print(f"Initial shape: {df.shape}")
        
        # Apply Feature Engineering
        df_processed = self.fe.preprocess(df)
        print(f"Processed shape: {df_processed.shape}")
        
        return df_processed

    def split_and_balance(self, df, target_col='isFraud', test_size=0.2):
        X = df.drop(columns=[target_col])
        y = df[target_col]

        # Stratified Split (keeps the fraud ratio consistent in train/test)
        print("Splitting data...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        # Apply SMOTE only on Training data
        print("Applying SMOTE to handle imbalance...")
        smote = SMOTE(random_state=42)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

        print(f"Training set size after SMOTE: {X_train_resampled.shape}")
        print(f"Test set size (original distribution): {X_test.shape}")

        return X_train_resampled, X_test, y_train_resampled, y_test