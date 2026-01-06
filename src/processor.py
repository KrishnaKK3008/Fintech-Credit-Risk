import pandas as pd
import os

class DataProcessor:
    def __init__(self, data_path='data/credit_risk_dataset.csv'):
        self.data_path = data_path

    def get_clean_data(self):
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Place your dataset at {self.data_path}")
            
        df = pd.read_csv(self.data_path)
        
        # Standardize column names
        df.columns = [col.lower().replace(' ', '_') for col in df.columns]
        
        # Quality Control
        df = df[df['person_age'] < 90]
        df = df[df['person_emp_length'] < 50]
        
        # Imputation
        df['loan_int_rate'] = df['loan_int_rate'].fillna(df['loan_int_rate'].median())
        df['person_emp_length'] = df['person_emp_length'].fillna(df['person_emp_length'].mode()[0])

        # Feature Engineering
        df['debt_to_income_ratio'] = df['loan_amnt'] / df['person_income']
        
        return df