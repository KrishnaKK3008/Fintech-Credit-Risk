import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime
from src.explainability import ModelExplainer

st.set_page_config(page_title="Credit Risk Management", layout="wide", page_icon="🏦")

st.markdown("""
    <style>
    .stApp { background-color: #0e1117; }
    section[data-testid="stSidebar"] { background-color: #1a1c24 !important; border-right: 1px solid #30363d; }
    h1, h2, h3, p, label { color: #ffffff !important; font-family: 'Inter', sans-serif; }
    .stMarkdown p { color: #8b949e !important; }
    .dark-card { 
        background-color: #1a1c24; 
        padding: 20px; 
        border-radius: 12px; 
        border: 1px solid #30363d; 
        margin-bottom: 20px;
        height: 100%; 
    }
    .stButton>button {
        background: linear-gradient(135deg, #007bff 0%, #00d4ff 100%) !important;
        color: white !important;
        width: 100%;
        border-radius: 8px !important;
        font-weight: bold !important;
        border: none !important;
        padding: 0.8rem;
    }
    [data-testid="stMetricValue"] { color: #00d4ff !important; }
    .opt-box {
        padding: 15px;
        border-radius: 10px;
        background-color: rgba(0, 212, 255, 0.1);
        border: 1px solid #00d4ff;
        margin-top: 10px;
    }
    </style>
    """, unsafe_allow_html=True)


def render_sensitivity_map(model, base_input):
    st.markdown('<div class="dark-card">', unsafe_allow_html=True)
    st.subheader("🌡️ Risk Sensitivity Heatmap")
    st.markdown("Stress testing: How income fluctuations and loan size impact risk.")
    
    incomes = [base_input['person_income'][0] * i for i in [0.8, 0.9, 1.0, 1.1, 1.2]]
    amounts = [base_input['loan_amnt'][0] * i for i in [0.8, 0.9, 1.0, 1.1, 1.2]]
    
    grid = []
    for a in amounts:
        row = []
        for i in incomes:
            temp_df = base_input.copy()
            temp_df['person_income'] = i
            temp_df['loan_amnt'] = a
            temp_df['debt_to_income_ratio'] = a/i if i > 0 else 0
            row.append(model.predict_proba(temp_df)[0][1])
        grid.append(row)

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor('#1a1c24')
    
    sns.heatmap(grid, 
                xticklabels=[f"${int(x/1000)}k" for x in incomes], 
                yticklabels=[f"${int(x/1000)}k" for x in amounts], 
                annot=True, fmt=".1%", cmap="RdYlGn_r", ax=ax,
                cbar_kws={'label': 'Default Probability'})
    
    ax.set_xlabel("Annual Income", color='white')
    ax.set_ylabel("Loan Amount", color='white')
    ax.tick_params(colors='white')
    plt.title("Risk Surface Area Stress Test", color='white', pad=20)
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)


with st.sidebar:
    st.markdown("### 📋 Application Details")
    st.divider()
    
    age = st.slider("Applicant Age", 18, 90, 30)
    income = st.number_input("Annual Income ($)", min_value=1000, value=55000)
    emp_len = st.slider("Years Employed", 0, 50, 5)
    home = st.selectbox("Home Status", ("RENT", "MORTGAGE", "OWN", "OTHER"))
    
    with st.expander("🛠️ Advanced Parameters"):
        intent = st.selectbox("Loan Intent", ("EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"))
        grade = st.selectbox("Risk Grade", ("A", "B", "C", "D", "E", "F", "G"))
        amount = st.number_input("Principal ($)", min_value=500, value=12000)
        rate = st.slider("Rate (%)", 1.0, 25.0, 11.5)
        default = st.radio("Prior Default Record?", ("N", "Y"), horizontal=True)

    st.markdown("<br>", unsafe_allow_html=True)
    analyze_btn = st.button("⚡ EXECUTE RISK ANALYSIS")

st.title("Credit Risk Management")
st.markdown("_Institutional Underwriting & Predictive Analytics Portal_")

if analyze_btn:
    try:
        dti = amount / income if income > 0 else 0
        input_df = pd.DataFrame([{
            'person_age': age, 'person_income': income, 'person_home_ownership': home,
            'person_emp_length': float(emp_len), 'loan_intent': intent, 'loan_grade': grade,
            'loan_amnt': amount, 'loan_int_rate': rate, 'cb_person_default_on_file': default,
            'debt_to_income_ratio': dti
        }])

        model_pipe = joblib.load('data/credit_model.pkl')
        prob = model_pipe.predict_proba(input_df)[0][1]
        
        if prob < 0.08:
            tier, color = "AUTO-APPROVE", "#00ff88"
        elif prob < 0.18:
            tier, color = "MANUAL REVIEW", "#ffd700"
        else:
            tier, color = "AUTO-DENY", "#ff4b4b"

        st.markdown(f"""
            <div style="border: 2px solid {color}; padding:30px; border-radius:15px; text-align:center; margin-bottom:25px;">
                <h1 style="color:{color} !important; margin:0; letter-spacing:2px; font-size: 3em;">{tier}</h1>
                <p style="color:white !important; margin-top:10px;">Calculated Default Probability: {prob:.2%}</p>
            </div>
        """, unsafe_allow_html=True)

        col_main_left, col_main_right = st.columns([1.2, 1])
        
        with col_main_left:
            # Metrics Row
            st.markdown('<div class="dark-card">', unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("Risk Score", f"{prob:.2%}")
            m2.metric("DTI Ratio", f"{dti:.2f}")
            m3.metric("Grade", grade)
            st.markdown('</div>', unsafe_allow_html=True)

            sub_col1, sub_col2 = st.columns(2)
            
            with sub_col1:
                st.markdown('<div class="dark-card">', unsafe_allow_html=True)
                st.subheader("📜 Underwriter Memo")
                risk_driver = "Debt-to-Income" if dti > 0.4 else "Loan Principal" if amount > 25000 else "Risk Grade"
                st.write(f"Application flagged as **{tier}**. Principal driver: **{risk_driver}**. Prior history: **{default}**.")
                st.markdown('</div>', unsafe_allow_html=True)

            with sub_col2:
                st.markdown('<div class="dark-card">', unsafe_allow_html=True)
                st.subheader("💡 Strategic Recovery")
                if tier == "AUTO-APPROVE":
                    st.success("Optimization not required: Low risk profile.")
                else:
                    target_prob, sim_amount, found = 0.179, amount, False
                    for _ in range(40):
                        sim_amount -= (amount * 0.025)
                        if sim_amount < 500: break
                        t_df = input_df.copy()
                        t_df['loan_amnt'], t_df['debt_to_income_ratio'] = sim_amount, sim_amount/income
                        if model_pipe.predict_proba(t_df)[0][1] <= target_prob:
                            found = True; break
                    
                    if found:
                        st.markdown(f'<div class="opt-box"><b>MAX PRINCIPAL:</b><h3>${sim_amount:,.0f}</h3>Eligible for Review</div>', unsafe_allow_html=True)
                    else:
                        st.warning("No recovery path via principal reduction.")
                st.markdown('</div>', unsafe_allow_html=True)

        with col_main_right:
            st.markdown('<div class="dark-card">', unsafe_allow_html=True)
            st.subheader("🔍 Explainable AI (SHAP)")
            explainer = ModelExplainer()
            shap_vals, names = explainer.explain_prediction(input_df)
            fig, ax = plt.subplots(figsize=(10, 7))
            fig.patch.set_facecolor('#1a1c24')
            ax.set_facecolor('#1a1c24')
            shap.bar_plot(shap_vals.flatten(), feature_names=names, show=False)
            plt.title("Factor Impact", color='white')
            plt.xticks(color='white'); plt.yticks(color='white')
            st.pyplot(fig)
            st.markdown('</div>', unsafe_allow_html=True)

        st.divider()
        render_sensitivity_map(model_pipe, input_df)

    except Exception as e:
        st.error(f"Critical System Error: {e}")
else:
    st.info("👈 Enter applicant details and execute analysis to begin.")