import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="🏥 Insurance Cost Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a3a5c 0%, #2980b9 100%);
        padding: 2rem; border-radius: 12px; text-align: center;
        color: white; margin-bottom: 2rem;
    }
    .result-card {
        background: linear-gradient(135deg, #27ae60, #2ecc71);
        padding: 1.5rem; border-radius: 12px; text-align: center;
        color: white; margin: 1rem 0;
    }
    .metric-card {
        background: #f0f4f8; padding: 1rem; border-radius: 10px;
        border-left: 4px solid #2980b9; margin: 0.5rem 0;
    }
    .warning-card {
        background: #fff3cd; border-left: 4px solid #ffc107;
        padding: 1rem; border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Load model artifacts
# ─────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model = joblib.load("best_model.pkl")
    scaler = joblib.load("scaler.pkl")
    with open("model_info.json") as f:
        info = json.load(f)
    return model, scaler, info

# Check if artifacts exist
artifacts_exist = (
    os.path.exists("best_model.pkl") and
    os.path.exists("scaler.pkl") and
    os.path.exists("model_info.json")
)

if artifacts_exist:
    model, scaler, model_info = load_artifacts()
    FEATURES = model_info["features"]
else:
    st.warning("⚠️ Model not found. Please run the Jupyter notebook first to train and save the model.")
    model, scaler, model_info = None, None, {}
    FEATURES = ['age', 'sex', 'bmi', 'children', 'smoker',
                'region_northwest', 'region_southeast', 'region_southwest']

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/hospital.png", width=80)
    st.title("Navigation")
    page = st.radio("", ["🔮 Predict Cost", "📊 Model Comparison", "ℹ️ About"], label_visibility="collapsed")
    st.divider()
    if artifacts_exist:
        st.success(f"✅ Model Loaded\n**{model_info.get('model_name', 'N/A')}**")
        st.metric("Test R²", f"{model_info.get('test_r2', 0):.4f}")
        st.metric("Test RMSE", f"${model_info.get('test_rmse', 0):,.0f}")

# ─────────────────────────────────────────────
# Page: Predict Cost
# ─────────────────────────────────────────────
if page == "🔮 Predict Cost":
    st.markdown("""
    <div class="main-header">
        <h1>🏥 Medical Insurance Cost Predictor</h1>
        <p>Enter patient details below to estimate annual insurance charges</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("Patient Information")

        age = st.slider("👤 Age", min_value=18, max_value=100, value=30, step=1)
        sex = st.radio("⚧ Gender", ["Female", "Male"], horizontal=True)
        bmi = st.slider("⚖️ BMI (Body Mass Index)", min_value=10.0, max_value=60.0, value=25.0, step=0.1,
                        help="Normal: 18.5–24.9 | Overweight: 25–29.9 | Obese: 30+")
        children = st.select_slider("👶 Number of Dependents", options=[0, 1, 2, 3, 4, 5], value=0)
        smoker = st.radio("🚬 Smoking Status", ["Non-Smoker", "Smoker"], horizontal=True)
        region = st.selectbox("📍 US Region", ["Northeast", "Northwest", "Southeast", "Southwest"])

        # BMI indicator
        if bmi < 18.5:
            bmi_status = "🟡 Underweight"
        elif bmi < 25:
            bmi_status = "🟢 Normal"
        elif bmi < 30:
            bmi_status = "🟠 Overweight"
        else:
            bmi_status = "🔴 Obese"
        st.caption(f"BMI Status: {bmi_status}")

    with col2:
        st.subheader("Prediction Result")

        if st.button("🔮 Predict Insurance Cost", type="primary", use_container_width=True):
            if not artifacts_exist:
                st.error("Model not loaded. Run the notebook first.")
            else:
                # Build feature vector
                sex_enc    = 1 if sex == "Male" else 0
                smoker_enc = 1 if smoker == "Smoker" else 0
                reg_nw = 1 if region == "Northwest" else 0
                reg_se = 1 if region == "Southeast" else 0
                reg_sw = 1 if region == "Southwest" else 0

                input_data = pd.DataFrame([[
                    age, sex_enc, bmi, children, smoker_enc,
                    reg_nw, reg_se, reg_sw
                ]], columns=FEATURES)

                prediction = model.predict(input_data)[0]
                prediction = max(0, prediction)

                # Display
                st.markdown(f"""
                <div class="result-card">
                    <h2>💰 Estimated Annual Premium</h2>
                    <h1 style="font-size:3rem;">${prediction:,.2f}</h1>
                    <p>Monthly: ${prediction/12:,.2f}</p>
                </div>
                """, unsafe_allow_html=True)

                # Risk factors
                st.subheader("📋 Risk Factor Summary")
                risk_score = 0

                facts = []
                if smoker == "Smoker":
                    facts.append(("🚬 Smoker", "High risk — smokers pay 3–4× more", "high"))
                    risk_score += 3
                if bmi >= 30:
                    facts.append(("⚖️ Obese BMI", f"BMI {bmi:.1f} — elevated health risk", "medium"))
                    risk_score += 2
                if age >= 50:
                    facts.append(("👤 Age 50+", "Higher age increases premium", "medium"))
                    risk_score += 1
                if children >= 3:
                    facts.append(("👶 3+ Dependents", "More dependents = higher coverage", "low"))
                    risk_score += 1

                if facts:
                    for name, desc, level in facts:
                        color = "#e74c3c" if level == "high" else "#f39c12" if level == "medium" else "#27ae60"
                        st.markdown(f"""
                        <div style="background:{color}20; border-left:4px solid {color};
                                    padding:0.6rem; border-radius:6px; margin:0.3rem 0;">
                            <b>{name}</b> — {desc}
                        </div>""", unsafe_allow_html=True)
                else:
                    st.success("✅ No major risk factors detected — relatively low-cost profile")

                # Comparison context
                st.divider()
                st.caption(f"Model: **{model_info.get('model_name', 'N/A')}** | R² = {model_info.get('test_r2', 0):.4f}")

        else:
            st.info("👈 Fill in the patient details and click **Predict** to get an estimate.")

            # Show dataset stats
            if os.path.exists("insurance.csv"):
                df_stats = pd.read_csv("insurance.csv")
                st.markdown("**📊 Dataset Reference:**")
                col_a, col_b = st.columns(2)
                col_a.metric("Avg Annual Charge", f"${df_stats['charges'].mean():,.0f}")
                col_b.metric("Median Annual Charge", f"${df_stats['charges'].median():,.0f}")
                col_a.metric("Smoker avg charge", f"${df_stats[df_stats.smoker=='yes']['charges'].mean():,.0f}")
                col_b.metric("Non-smoker avg charge", f"${df_stats[df_stats.smoker=='no']['charges'].mean():,.0f}")

# ─────────────────────────────────────────────
# Page: Model Comparison
# ─────────────────────────────────────────────
elif page == "📊 Model Comparison":
    st.title("📊 Model Performance Comparison")

    if not artifacts_exist:
        st.warning("Run the Jupyter notebook to generate model results.")
    else:
        all_results = model_info.get("all_results", {})

        if all_results:
            df_res = pd.DataFrame(all_results).T
            df_res = df_res.sort_values("Test R²", ascending=False)

            # Best model highlight
            best = df_res.index[0]
            st.success(f"🏆 **Best Model: {best}** — Test R² = {float(df_res.loc[best, 'Test R²']):.4f}")

            # Table
            st.subheader("Full Comparison Table")
            format_dict = {
                "Test R²":   "{:.4f}",
                "Train R²":  "{:.4f}",
                "Test RMSE": "${:,.0f}",
                "Train RMSE":"${:,.0f}",
            }

            styled_df = df_res[["Train RMSE","Test RMSE","Train R²","Test R²","Overfitting"]].copy()
            styled_df["Train RMSE"] = styled_df["Train RMSE"].astype(float).apply(lambda x: f"${x:,.0f}")
            styled_df["Test RMSE"]  = styled_df["Test RMSE"].astype(float).apply(lambda x: f"${x:,.0f}")
            styled_df["Train R²"]   = styled_df["Train R²"].astype(float).apply(lambda x: f"{x:.4f}")
            styled_df["Test R²"]    = styled_df["Test R²"].astype(float).apply(lambda x: f"{x:.4f}")

            st.dataframe(styled_df, use_container_width=True)

            # Chart
            st.subheader("Test R² Comparison")
            fig, ax = plt.subplots(figsize=(10, 5))
            models = df_res.index.tolist()
            test_r2_vals = df_res["Test R²"].astype(float).values
            colors = ['gold' if m == best else 'steelblue' for m in models]
            bars = ax.barh(models, test_r2_vals, color=colors, edgecolor='white')
            ax.set_xlabel("Test R²")
            ax.set_title("Model Test R² Comparison", fontweight="bold")
            ax.axvline(x=0.85, color='red', linestyle='--', alpha=0.6, label='0.85 line')
            for bar, val in zip(bars, test_r2_vals):
                ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                        f"{val:.4f}", va='center', fontsize=9)
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)

# ─────────────────────────────────────────────
# Page: About
# ─────────────────────────────────────────────
elif page == "ℹ️ About":
    st.title("ℹ️ About This Project")
    st.markdown("""
    ## 🏥 Medical Insurance Cost Prediction

    This project builds a machine learning pipeline to predict individual medical insurance charges
    based on patient demographic and health-related features.

    ---

    ### 📁 Dataset Features
    | Feature | Description |
    |---------|-------------|
    | age | Age of the primary beneficiary |
    | sex | Gender (male / female) |
    | bmi | Body Mass Index (kg/m²) |
    | children | Number of dependents |
    | smoker | Smoking status (yes / no) |
    | region | US residential region |
    | charges | Annual insurance cost (**target**) |

    ---

    ### 🔬 Models Trained
    - Linear Regression, Ridge, Lasso
    - Decision Tree, Random Forest, Extra Trees, Bagging
    - Gradient Boosting (+ hyperparameter tuned), AdaBoost
    - Support Vector Regression (SVR)
    - K-Nearest Neighbors (KNN)
    - Stacking Ensemble

    ---

    ### 🚀 Deployment
    This app is deployed via **Streamlit Cloud**.
    Run locally with:
    ```bash
    streamlit run app.py
    ```

    ---
    ### 📦 Files
    - `Medical_Insurance_Cost_Prediction.ipynb` — Full analysis notebook
    - `app.py` — This Streamlit app
    - `insurance.csv` — Dataset
    - `best_model.pkl` — Trained best model
    - `scaler.pkl` — Feature scaler
    - `model_info.json` — Model metadata
    """)
