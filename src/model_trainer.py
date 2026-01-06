import os
import joblib
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from src.processor import DataProcessor

class ModelTrainer:
    def train_model(self):
        processor = DataProcessor()
        df = processor.get_clean_data()

        X = df.drop('loan_status', axis=1)
        y = df['loan_status'].astype(int)

        num_cols = ['person_age', 'person_income', 'person_emp_length', 'loan_amnt', 'loan_int_rate', 'debt_to_income_ratio']
        cat_cols = ['person_home_ownership', 'loan_intent', 'loan_grade', 'cb_person_default_on_file']

        preprocessor = ColumnTransformer([
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
        ])

        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('smote', SMOTE(random_state=42)),
            ('clf', XGBClassifier(random_state=42))
        ])

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        pipeline.fit(X_train, y_train)

        os.makedirs('data', exist_ok=True)
        joblib.dump(pipeline, 'data/credit_model.pkl')
        print("✅ Local Model saved to data/credit_model.pkl")

if __name__ == "__main__":
    ModelTrainer().train_model()