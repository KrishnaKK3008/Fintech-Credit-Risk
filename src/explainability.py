import joblib
import pandas as pd
import shap

class ModelExplainer:
    def __init__(self, model_path='data/credit_model.pkl'):
        self.pipeline = joblib.load(model_path)
        self.model = self.pipeline.named_steps['clf']
        self.preprocessor = self.pipeline.named_steps['preprocessor']

    def explain_prediction(self, input_df):
        transformed = self.preprocessor.transform(input_df)
        
        cat_features = self.preprocessor.named_transformers_['cat'].get_feature_names_out()
        num_features = ['person_age', 'person_income', 'person_emp_length', 'loan_amnt', 'loan_int_rate', 'debt_to_income_ratio']
        all_features = list(num_features) + list(cat_features)

        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(transformed)
        
        # Handle different SHAP output formats
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
            
        return shap_values, all_features