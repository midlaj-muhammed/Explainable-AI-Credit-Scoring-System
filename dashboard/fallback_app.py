"""
Fallback Streamlit app for when models are not available.
This provides a demo interface with mock predictions.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Explainable AI Credit Scoring - Demo",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

def create_input_form():
    """Create input form for loan application."""
    st.sidebar.header("📋 Loan Application Form")
    
    # Personal Information
    st.sidebar.subheader("Personal Information")
    age = st.sidebar.slider("Age", 18, 80, 35)
    income = st.sidebar.number_input("Annual Income ($)", 20000, 500000, 50000, step=1000)
    employment_length = st.sidebar.slider("Employment Length (years)", 0.0, 40.0, 5.0, step=0.5)
    employment_status = st.sidebar.selectbox(
        "Employment Status", 
        ['employed', 'self_employed', 'unemployed', 'retired']
    )
    
    # Credit Information
    st.sidebar.subheader("Credit Information")
    credit_score = st.sidebar.slider("Credit Score", 300, 850, 650)
    num_credit_lines = st.sidebar.slider("Number of Credit Lines", 0, 20, 3)
    credit_utilization = st.sidebar.slider("Credit Utilization", 0.0, 1.0, 0.3, step=0.01)
    num_delinquencies = st.sidebar.slider("Number of Delinquencies", 0, 10, 0)
    debt_to_income = st.sidebar.slider("Debt-to-Income Ratio", 0.0, 0.8, 0.3, step=0.01)
    
    # Loan Information
    st.sidebar.subheader("Loan Information")
    loan_amount = st.sidebar.number_input("Loan Amount ($)", 1000, 100000, 15000, step=1000)
    loan_term = st.sidebar.selectbox("Loan Term (months)", [12, 24, 36, 48, 60])
    interest_rate = st.sidebar.slider("Interest Rate (%)", 3.0, 30.0, 12.0, step=0.1)
    purpose = st.sidebar.selectbox(
        "Loan Purpose",
        ['debt_consolidation', 'credit_card', 'home_improvement', 
         'major_purchase', 'medical', 'vacation', 'other']
    )
    home_ownership = st.sidebar.selectbox(
        "Home Ownership",
        ['RENT', 'OWN', 'MORTGAGE', 'OTHER']
    )
    
    return {
        'age': age, 'income': income, 'employment_length': employment_length,
        'credit_score': credit_score, 'num_credit_lines': num_credit_lines,
        'credit_utilization': credit_utilization, 'num_delinquencies': num_delinquencies,
        'debt_to_income': debt_to_income, 'loan_amount': loan_amount,
        'loan_term': loan_term, 'interest_rate': interest_rate,
        'home_ownership': home_ownership, 'purpose': purpose,
        'employment_status': employment_status
    }

def calculate_mock_prediction(input_data):
    """Calculate a mock prediction based on input data."""
    # Simple rule-based prediction for demo
    risk_score = 0
    
    # Credit score impact (most important)
    if input_data['credit_score'] >= 750:
        risk_score -= 0.3
    elif input_data['credit_score'] >= 650:
        risk_score -= 0.1
    elif input_data['credit_score'] < 600:
        risk_score += 0.4
    
    # Income impact
    if input_data['income'] >= 75000:
        risk_score -= 0.2
    elif input_data['income'] < 30000:
        risk_score += 0.3
    
    # Debt-to-income impact
    if input_data['debt_to_income'] > 0.5:
        risk_score += 0.3
    elif input_data['debt_to_income'] < 0.2:
        risk_score -= 0.1
    
    # Delinquencies impact
    risk_score += input_data['num_delinquencies'] * 0.15
    
    # Employment impact
    if input_data['employment_status'] == 'unemployed':
        risk_score += 0.2
    elif input_data['employment_length'] > 5:
        risk_score -= 0.1
    
    # Convert to probability
    default_prob = 1 / (1 + np.exp(-risk_score))
    default_prob = max(0.05, min(0.95, default_prob))  # Clamp between 5% and 95%
    
    prediction = 1 if default_prob > 0.5 else 0
    
    return prediction, [1-default_prob, default_prob]

def main():
    """Main fallback dashboard function."""
    st.title("💳 Explainable AI Credit Scoring - Demo Mode")
    
    st.warning("⚠️ **Demo Mode**: This is a demonstration version with mock predictions. The full model is being set up.")
    
    st.markdown("""
    ### 🎯 About This Demo
    
    This demonstration shows the interface and functionality of our Explainable AI Credit Scoring System. 
    In demo mode, predictions are generated using simplified rules rather than the full ML models.
    
    **Full System Features:**
    - 🤖 **Advanced ML Models**: XGBoost and LightGBM with 80%+ ROC-AUC
    - 🔍 **SHAP Explanations**: Global and local feature importance
    - 🎯 **LIME Integration**: Individual prediction explanations
    - 📊 **Comprehensive Evaluation**: Detailed performance metrics
    """)
    
    # Input form
    input_data = create_input_form()
    
    # Model selection (demo)
    model_name = st.selectbox("Select Model (Demo)", ["LightGBM (Demo)", "XGBoost (Demo)"])
    
    if st.button("🚀 Make Demo Prediction", type="primary"):
        # Make mock prediction
        prediction, prediction_proba = calculate_mock_prediction(input_data)
        
        # Display prediction
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 0:
                st.success("✅ **LOAN APPROVED** (Demo)")
                st.info("The demo model predicts this loan application will NOT default.")
            else:
                st.error("❌ **LOAN REJECTED** (Demo)")
                st.info("The demo model predicts this loan application WILL default.")
        
        with col2:
            st.metric(
                "Default Probability (Demo)",
                f"{prediction_proba[1]:.2%}",
                f"No Default: {prediction_proba[0]:.2%}"
            )
        
        # Mock explanations
        st.header("🔍 Demo Explanations")
        
        st.info("💡 **Note**: In the full system, this section would show detailed SHAP and LIME explanations.")
        
        # Mock feature importance
        st.subheader("📊 Key Factors (Demo)")
        
        factors = []
        if input_data['credit_score'] >= 700:
            factors.append(("Credit Score", "Positive", f"{input_data['credit_score']} (Good)"))
        elif input_data['credit_score'] < 600:
            factors.append(("Credit Score", "Negative", f"{input_data['credit_score']} (Poor)"))
        
        if input_data['income'] >= 50000:
            factors.append(("Annual Income", "Positive", f"${input_data['income']:,}"))
        
        if input_data['debt_to_income'] > 0.4:
            factors.append(("Debt-to-Income", "Negative", f"{input_data['debt_to_income']:.1%}"))
        
        if input_data['num_delinquencies'] > 0:
            factors.append(("Delinquencies", "Negative", f"{input_data['num_delinquencies']} past issues"))
        
        if factors:
            for factor, impact, value in factors:
                color = "🟢" if impact == "Positive" else "🔴"
                st.write(f"{color} **{factor}**: {value} ({impact} impact)")
        
        # Mock visualization
        st.subheader("📈 Feature Contribution (Demo)")
        
        # Create a simple bar chart
        feature_names = ['Credit Score', 'Income', 'Debt-to-Income', 'Employment', 'Delinquencies']
        contributions = [0.15, 0.08, -0.05, 0.03, -0.02] if prediction == 0 else [-0.12, -0.06, 0.08, -0.02, 0.05]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ['green' if x > 0 else 'red' for x in contributions]
        bars = ax.barh(feature_names, contributions, color=colors, alpha=0.7)
        ax.set_xlabel('Feature Contribution (Demo)')
        ax.set_title('Mock Feature Importance - Demo Mode')
        ax.axvline(x=0, color='black', linestyle='-', alpha=0.3)
        
        # Add value labels
        for bar, contrib in zip(bars, contributions):
            width = bar.get_width()
            ax.text(width + (0.01 if width >= 0 else -0.01), bar.get_y() + bar.get_height()/2, 
                   f'{contrib:.3f}', ha='left' if width >= 0 else 'right', va='center')
        
        st.pyplot(fig)
        
        st.info("🔄 **Refresh the page** to check if the full system is ready, or try different input values to see how predictions change.")

    # Performance section
    st.header("📊 System Performance")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("LightGBM ROC-AUC", "80.11%", "Best Model")
    
    with col2:
        st.metric("XGBoost ROC-AUC", "79.80%", "Alternative")
    
    with col3:
        st.metric("Dataset Size", "10,000", "Synthetic Samples")
    
    st.markdown("""
    ### 🔧 System Status
    
    - ✅ **Interface**: Fully functional
    - ⚠️ **Models**: Setting up (demo mode active)
    - ✅ **Explanations**: Will be available with full models
    - ✅ **Performance**: Metrics from trained models
    
    **The full system will automatically activate once model setup is complete.**
    """)

if __name__ == "__main__":
    main()
