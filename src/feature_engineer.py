# src/feature_engineer.py
import pandas as pd
import numpy as np

class FeatureEngineer:
    def __init__(self):
        pass

    def preprocess(self, df: pd.DataFrame, is_training=True):
        """
        Main pipeline to transform raw data into model-ready features.
        """
        df = df.copy()

        # 1. Filter irrelevant transaction types
        # Fraud only happens in TRANSFER and CASH_OUT in this specific dataset
        df = df[df['type'].isin(['TRANSFER', 'CASH_OUT'])]

        # 2. Feature Engineering
        
        # Error in origin account balance (system error or fraud artifact)
        #Ideally: newbalanceOrig = oldbalanceOrg - amount
        df['errorBalanceOrig'] = df['newbalanceOrig'] + df['amount'] - df['oldbalanceOrg']
        
        # Error in dest account balance
        #Ideally: newbalanceDest = oldbalanceDest + amount
        df['errorBalanceDest'] = df['oldbalanceDest'] + df['amount'] - df['newbalanceDest']

        # Ratio of amount to old balance (Is he emptying the account?)
        # Add small epsilon to avoid div by zero
        df['amount_ratio'] = df['amount'] / (df['oldbalanceOrg'] + 0.001)

        # 3. Handle Categorical Data (One-Hot Encoding for 'type')
        # Since we filtered to only 2 types, we can just map them to 0/1
        df['type_TRANSFER'] = (df['type'] == 'TRANSFER').astype(int)
        df['type_CASH_OUT'] = (df['type'] == 'CASH_OUT').astype(int)

        # 4. Drop columns not needed for model
        # nameOrig and nameDest are high cardinality strings (IDs) - usually dropped for this specific simplified model
        # isFlaggedFraud is a rule-based column in the raw data, usually we drop it to learn our own rules
        cols_to_drop = ['nameOrig', 'nameDest', 'isFlaggedFraud', 'type']
        
        # specific handling if columns exist
        existing_drop = [c for c in cols_to_drop if c in df.columns]
        df = df.drop(columns=existing_drop)

        return df