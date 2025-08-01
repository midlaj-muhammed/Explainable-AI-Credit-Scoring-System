#!/usr/bin/env python3
"""
Setup script for Streamlit Cloud deployment.
This script ensures all necessary files are generated before the dashboard starts.
"""

import os
import sys
from pathlib import Path
import subprocess
import streamlit as st

def check_and_create_directories():
    """Create necessary directories if they don't exist."""
    directories = [
        "data/raw",
        "data/processed", 
        "data/synthetic",
        "models",
        "docs",
        "logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        # Create .gitkeep files for empty directories
        gitkeep_file = Path(directory) / ".gitkeep"
        if not gitkeep_file.exists():
            gitkeep_file.touch()

def check_models_exist():
    """Check if required model files exist."""
    required_files = [
        "models/XGBoost_model.joblib",
        "models/LightGBM_model.joblib", 
        "models/feature_names.joblib",
        "models/scalers.joblib",
        "models/encoders.joblib",
        "models/imputers.joblib"
    ]
    
    missing_files = []
    for file_path in required_files:
        if not Path(file_path).exists():
            missing_files.append(file_path)
    
    return missing_files

def check_data_exists():
    """Check if processed data exists."""
    required_data_files = [
        "data/synthetic/credit_data.csv",
        "data/processed/X_train.csv",
        "data/processed/X_test.csv", 
        "data/processed/y_train.csv",
        "data/processed/y_test.csv"
    ]
    
    missing_files = []
    for file_path in required_data_files:
        if not Path(file_path).exists():
            missing_files.append(file_path)
    
    return missing_files

def run_pipeline_step(script_path, description):
    """Run a pipeline step and handle errors."""
    try:
        print(f"🔄 {description}...")
        result = subprocess.run([sys.executable, script_path], 
                              capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0:
            print(f"✅ {description} completed successfully")
            return True
        else:
            print(f"❌ {description} failed:")
            print(f"Error: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"⏰ {description} timed out")
        return False
    except Exception as e:
        print(f"❌ {description} failed with exception: {e}")
        return False

def setup_for_streamlit():
    """Main setup function for Streamlit deployment."""
    print("🚀 Setting up Explainable AI Credit Scoring for Streamlit...")
    
    # Create directories
    check_and_create_directories()
    
    # Check if models exist
    missing_models = check_models_exist()
    missing_data = check_data_exists()
    
    if not missing_models and not missing_data:
        print("✅ All required files exist. Setup complete!")
        return True
    
    print(f"📋 Missing files detected:")
    if missing_models:
        print(f"   Models: {missing_models}")
    if missing_data:
        print(f"   Data: {missing_data}")
    
    # Generate data if missing
    if missing_data:
        print("🔄 Generating synthetic data...")
        if not run_pipeline_step("src/data/generate_data.py", "Data generation"):
            return False
            
        if not run_pipeline_step("src/data/preprocessing.py", "Data preprocessing"):
            return False
    
    # Train models if missing
    if missing_models:
        print("🔄 Training models...")
        if not run_pipeline_step("src/models/train_models.py", "Model training"):
            return False
    
    # Generate explanations if needed
    explanation_files = ["models/explanations.joblib"]
    missing_explanations = [f for f in explanation_files if not Path(f).exists()]
    
    if missing_explanations:
        print("🔄 Generating explanations...")
        run_pipeline_step("src/interpretability/explainer.py", "Explanation generation")
    
    print("🎉 Setup completed successfully!")
    return True

def streamlit_setup_with_progress():
    """Setup with Streamlit progress indicators."""
    if 'setup_complete' not in st.session_state:
        st.session_state.setup_complete = False
    
    if not st.session_state.setup_complete:
        with st.spinner("🔄 Setting up the application... This may take a few minutes on first run."):
            # Create a progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Step 1: Check directories
            status_text.text("Creating directories...")
            check_and_create_directories()
            progress_bar.progress(20)
            
            # Step 2: Check files
            status_text.text("Checking required files...")
            missing_models = check_models_exist()
            missing_data = check_data_exists()
            progress_bar.progress(40)
            
            if missing_data:
                status_text.text("Generating synthetic data...")
                run_pipeline_step("src/data/generate_data.py", "Data generation")
                progress_bar.progress(60)
                
                status_text.text("Preprocessing data...")
                run_pipeline_step("src/data/preprocessing.py", "Data preprocessing")
                progress_bar.progress(70)
            
            if missing_models:
                status_text.text("Training models... (this may take a while)")
                run_pipeline_step("src/models/train_models.py", "Model training")
                progress_bar.progress(90)
            
            status_text.text("Finalizing setup...")
            progress_bar.progress(100)
            
            st.session_state.setup_complete = True
            status_text.text("✅ Setup complete!")
            
            # Clear progress indicators after a short delay
            import time
            time.sleep(2)
            progress_bar.empty()
            status_text.empty()

if __name__ == "__main__":
    setup_for_streamlit()
