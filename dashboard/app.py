"""
Streamlit dashboard for Explainable AI Credit Scoring System.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import shap
import lime
import lime.lime_tabular
from pathlib import Path
import sys
import os
import subprocess

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Import setup function
try:
    from setup_for_streamlit import streamlit_setup_with_progress, check_models_exist, check_data_exists
except ImportError:
    # Fallback if setup script is not available
    def streamlit_setup_with_progress():
        pass
    def check_models_exist():
        return []
    def check_data_exists():
        return []

from data.preprocessing import CreditDataPreprocessor
from interpretability.explainer import ModelExplainer

# Page configuration
st.set_page_config(
    page_title="Explainable AI Credit Scoring",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .prediction-approved {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #c3e6cb;
    }
    .prediction-rejected {
        background-color: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #f5c6cb;
    }
</style>
""", unsafe_allow_html=True)


def ensure_setup():
    """Ensure all required files exist before loading."""
    missing_models = check_models_exist()
    missing_data = check_data_exists()

    if missing_models or missing_data:
        st.warning("⚠️ Setting up the application for first use...")
        streamlit_setup_with_progress()

        # Recheck after setup
        missing_models = check_models_exist()
        missing_data = check_data_exists()

        if missing_models or missing_data:
            st.error("❌ Setup failed. Some required files are still missing.")
            st.error(f"Missing models: {missing_models}")
            st.error(f"Missing data: {missing_data}")
            st.stop()

@st.cache_data
def load_models_and_data():
    """Load models and preprocessors."""
    try:
        models_path = Path("models")

        # Check if model files exist
        if not (models_path / "XGBoost_model.joblib").exists():
            st.error("❌ Model files not found. Please ensure the setup is complete.")
            st.info("💡 This usually happens on first deployment. The app will set up automatically.")
            st.stop()

        # Load models
        xgb_model = joblib.load(models_path / "XGBoost_model.joblib")
        lgb_model = joblib.load(models_path / "LightGBM_model.joblib")

        # Load preprocessors
        preprocessor = CreditDataPreprocessor()
        preprocessor.load_preprocessors()

        # Load feature names
        feature_names = joblib.load(models_path / "feature_names.joblib")

        # Load sample data for LIME
        data_path = Path("data/processed")
        X_train = pd.read_csv(data_path / "X_train.csv")

        return {
            'XGBoost': xgb_model,
            'LightGBM': lgb_model
        }, preprocessor, feature_names, X_train

    except Exception as e:
        st.error(f"❌ Error loading models and data: {e}")
        st.info("💡 This might be the first run. Setting up the application...")
        st.stop()


@st.cache_data
def load_evaluation_results():
    """Load model evaluation results."""
    models_path = Path("models")
    
    evaluation_metrics = joblib.load(models_path / "evaluation_metrics.joblib")
    cv_results = joblib.load(models_path / "cv_results.joblib")
    
    return evaluation_metrics, cv_results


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
    
    # Create input dataframe
    input_data = pd.DataFrame({
        'age': [age],
        'income': [income],
        'employment_length': [employment_length],
        'credit_score': [credit_score],
        'num_credit_lines': [num_credit_lines],
        'credit_utilization': [credit_utilization],
        'num_delinquencies': [num_delinquencies],
        'debt_to_income': [debt_to_income],
        'loan_amount': [loan_amount],
        'loan_term': [loan_term],
        'interest_rate': [interest_rate],
        'home_ownership': [home_ownership],
        'purpose': [purpose],
        'employment_status': [employment_status]
    })
    
    return input_data


def make_prediction(models, preprocessor, input_data, model_name):
    """Make prediction using the selected model."""
    # Preprocess input data
    processed_data = preprocessor.transform(input_data)
    
    # Make prediction
    model = models[model_name]
    prediction = model.predict(processed_data)[0]
    prediction_proba = model.predict_proba(processed_data)[0]
    
    return prediction, prediction_proba, processed_data


def create_shap_explanation(model, processed_data, feature_names, model_name):
    """Create SHAP explanation for the prediction."""
    try:
        # Initialize SHAP explainer
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(processed_data)
        
        # For binary classification, get positive class SHAP values
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        # Create SHAP waterfall plot
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_values[0],
                base_values=explainer.expected_value if hasattr(explainer, 'expected_value') else 0,
                data=processed_data.iloc[0].values,
                feature_names=feature_names
            ),
            show=False
        )
        plt.title(f'SHAP Explanation - {model_name}')
        plt.tight_layout()
        
        return fig, shap_values[0]
        
    except Exception as e:
        st.error(f"Error creating SHAP explanation: {e}")
        return None, None


def create_lime_explanation(model, processed_data, X_train, feature_names):
    """Create LIME explanation for the prediction."""
    try:
        # Initialize LIME explainer
        explainer = lime.lime_tabular.LimeTabularExplainer(
            X_train.values,
            feature_names=feature_names,
            class_names=['No Default', 'Default'],
            mode='classification',
            discretize_continuous=True,
            random_state=42
        )
        
        # Generate explanation
        explanation = explainer.explain_instance(
            processed_data.iloc[0].values,
            model.predict_proba,
            num_features=10,
            top_labels=2
        )
        
        # Extract explanation data
        features = explanation.as_list(label=1)  # Positive class
        feature_names_lime = [f[0] for f in features]
        feature_values = [f[1] for f in features]
        
        # Create plot
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ['red' if x < 0 else 'green' for x in feature_values]
        ax.barh(range(len(feature_names_lime)), feature_values, color=colors, alpha=0.7)
        ax.set_yticks(range(len(feature_names_lime)))
        ax.set_yticklabels(feature_names_lime)
        ax.set_xlabel('Feature Contribution')
        ax.set_title('LIME Explanation')
        ax.axvline(x=0, color='black', linestyle='-', alpha=0.3)
        plt.tight_layout()
        
        return fig, features
        
    except Exception as e:
        st.error(f"Error creating LIME explanation: {e}")
        return None, None


def display_model_performance(evaluation_metrics, cv_results):
    """Display model performance metrics."""
    st.header("📊 Model Performance")
    
    # Create metrics comparison
    metrics_data = []
    for model_name, metrics in evaluation_metrics.items():
        if model_name in ['XGBoost', 'LightGBM']:
            metrics_data.append({
                'Model': model_name,
                'ROC-AUC': metrics['roc_auc'],
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1']
            })
    
    df_metrics = pd.DataFrame(metrics_data)
    
    # Display metrics table
    st.subheader("Test Set Performance")
    st.dataframe(df_metrics, use_container_width=True)
    
    # Create metrics comparison chart
    fig = px.bar(
        df_metrics.melt(id_vars=['Model'], var_name='Metric', value_name='Score'),
        x='Metric', y='Score', color='Model',
        title='Model Performance Comparison',
        barmode='group'
    )
    fig.update_layout(yaxis_range=[0, 1])
    st.plotly_chart(fig, use_container_width=True)
    
    # Cross-validation results
    st.subheader("Cross-Validation Results")
    cv_data = []
    for model_name, cv_result in cv_results.items():
        cv_data.append({
            'Model': model_name,
            'ROC-AUC (CV)': f"{cv_result['roc_auc']['mean']:.4f} ± {cv_result['roc_auc']['std']:.4f}",
            'Accuracy (CV)': f"{cv_result['accuracy']['mean']:.4f} ± {cv_result['accuracy']['std']:.4f}",
            'F1-Score (CV)': f"{cv_result['f1']['mean']:.4f} ± {cv_result['f1']['std']:.4f}"
        })
    
    df_cv = pd.DataFrame(cv_data)
    st.dataframe(df_cv, use_container_width=True)


def main():
    """Main dashboard function."""
    # Header
    st.markdown('<h1 class="main-header">💳 Explainable AI Credit Scoring</h1>',
                unsafe_allow_html=True)

    # Ensure setup is complete
    ensure_setup()

    # Load models and data
    try:
        models, preprocessor, feature_names, X_train = load_models_and_data()
        evaluation_metrics, cv_results = load_evaluation_results()
    except Exception as e:
        st.error(f"❌ Error loading models and data: {e}")
        st.info("💡 Switching to demo mode. Please refresh the page later when setup is complete.")

        # Import and run fallback app
        try:
            from fallback_app import main as fallback_main
            fallback_main()
            return
        except ImportError:
            st.error("Demo mode not available. Please check the deployment.")
            st.stop()
    
    # Sidebar for navigation
    st.sidebar.title("🧭 Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["🏠 Home", "🔮 Make Prediction", "📊 Model Performance", "📚 About"]
    )
    
    if page == "🏠 Home":
        st.header("Welcome to Explainable AI Credit Scoring")
        
        st.markdown("""
        This application demonstrates an explainable AI system for credit scoring that provides 
        transparent and interpretable loan approval decisions.
        
        ### 🎯 Key Features:
        - **Advanced ML Models**: XGBoost and LightGBM with optimized performance
        - **Explainable AI**: SHAP and LIME explanations for every prediction
        - **Comprehensive Evaluation**: ROC-AUC optimization with detailed metrics
        - **Interactive Dashboard**: Real-time predictions with visual explanations
        
        ### 🚀 How to Use:
        1. Navigate to "Make Prediction" to input loan application details
        2. Select your preferred model (XGBoost or LightGBM)
        3. Get instant predictions with detailed explanations
        4. View model performance metrics in the "Model Performance" section
        
        ### 📈 Model Performance Summary:
        """)
        
        # Quick performance overview
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(
                "Best Model", 
                "LightGBM",
                f"ROC-AUC: {evaluation_metrics['LightGBM']['roc_auc']:.4f}"
            )
        
        with col2:
            st.metric(
                "XGBoost Performance",
                f"ROC-AUC: {evaluation_metrics['XGBoost']['roc_auc']:.4f}",
                f"Accuracy: {evaluation_metrics['XGBoost']['accuracy']:.4f}"
            )
    
    elif page == "🔮 Make Prediction":
        st.header("🔮 Loan Default Prediction")
        
        # Input form
        input_data = create_input_form()
        
        # Model selection
        model_name = st.selectbox("Select Model", ["LightGBM", "XGBoost"])
        
        if st.button("🚀 Make Prediction", type="primary"):
            with st.spinner("Making prediction..."):
                # Make prediction
                prediction, prediction_proba, processed_data = make_prediction(
                    models, preprocessor, input_data, model_name
                )
                
                # Display prediction
                col1, col2 = st.columns(2)
                
                with col1:
                    if prediction == 0:
                        st.markdown(
                            '<div class="prediction-approved"><h3>✅ LOAN APPROVED</h3>'
                            '<p>The model predicts this loan application will NOT default.</p></div>',
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            '<div class="prediction-rejected"><h3>❌ LOAN REJECTED</h3>'
                            '<p>The model predicts this loan application WILL default.</p></div>',
                            unsafe_allow_html=True
                        )
                
                with col2:
                    st.metric(
                        "Default Probability",
                        f"{prediction_proba[1]:.2%}",
                        f"No Default: {prediction_proba[0]:.2%}"
                    )
                
                # Explanations
                st.header("🔍 Prediction Explanations")
                
                tab1, tab2 = st.tabs(["SHAP Explanation", "LIME Explanation"])
                
                with tab1:
                    st.subheader("SHAP (SHapley Additive exPlanations)")
                    st.write("SHAP values show how each feature contributes to the prediction.")
                    
                    shap_fig, shap_values = create_shap_explanation(
                        models[model_name], processed_data, feature_names, model_name
                    )
                    
                    if shap_fig:
                        st.pyplot(shap_fig)
                        
                        # Feature importance table
                        if shap_values is not None:
                            importance_df = pd.DataFrame({
                                'Feature': feature_names,
                                'SHAP Value': shap_values,
                                'Absolute Impact': np.abs(shap_values)
                            }).sort_values('Absolute Impact', ascending=False)
                            
                            st.subheader("Feature Contributions")
                            st.dataframe(importance_df, use_container_width=True)
                
                with tab2:
                    st.subheader("LIME (Local Interpretable Model-agnostic Explanations)")
                    st.write("LIME explains individual predictions by approximating the model locally.")
                    
                    lime_fig, lime_features = create_lime_explanation(
                        models[model_name], processed_data, X_train, feature_names
                    )
                    
                    if lime_fig:
                        st.pyplot(lime_fig)
                        
                        # LIME explanation table
                        if lime_features:
                            lime_df = pd.DataFrame(lime_features, columns=['Feature', 'Contribution'])
                            st.subheader("LIME Feature Contributions")
                            st.dataframe(lime_df, use_container_width=True)
    
    elif page == "📊 Model Performance":
        display_model_performance(evaluation_metrics, cv_results)
    
    elif page == "📚 About":
        st.header("📚 About This Application")
        
        st.markdown("""
        ### 🎯 Project Overview
        This Explainable AI Credit Scoring system demonstrates how machine learning can be used 
        responsibly in financial decision-making by providing transparent and interpretable predictions.
        
        ### 🔧 Technical Implementation
        - **Models**: XGBoost and LightGBM with hyperparameter optimization
        - **Data Handling**: SMOTE for class imbalance, comprehensive preprocessing
        - **Explainability**: SHAP for global/local explanations, LIME for instance-level insights
        - **Evaluation**: ROC-AUC optimization, cross-validation, comprehensive metrics
        - **Interface**: Streamlit dashboard with interactive visualizations
        
        ### 📊 Dataset Information
        - **Samples**: 10,000 synthetic credit applications
        - **Features**: 14 features including demographics, credit history, and loan details
        - **Target**: Binary classification (default/no default)
        - **Class Distribution**: Balanced using SMOTE (originally 15% default rate)
        
        ### 🎓 Key Learnings
        - **Model Performance**: Both models achieve >80% ROC-AUC
        - **Feature Importance**: Credit score, income, and delinquencies are top predictors
        - **Explainability**: SHAP and LIME provide complementary insights
        - **Fairness**: Transparent decision-making enables bias detection and mitigation
        
        ### 🔮 Future Enhancements
        - Real-time model monitoring and drift detection
        - A/B testing framework for model comparison
        - Advanced fairness metrics and bias mitigation
        - Integration with external credit bureaus
        """)


if __name__ == "__main__":
    main()
