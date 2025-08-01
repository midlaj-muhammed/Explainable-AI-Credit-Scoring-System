# Explainable AI Credit Scoring System

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://explainable-ai-credit-scoring.streamlit.app/)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?style=flat&logo=streamlit)](https://explainable-ai-credit-scoring.streamlit.app/)

A comprehensive machine learning system for credit scoring with advanced model interpretability features, built with XGBoost, LightGBM, SHAP, and LIME.

## 🌐 **[Try the Live Demo!](https://explainable-ai-credit-scoring.streamlit.app/)**

Experience the full functionality of our Explainable AI Credit Scoring System through our interactive web application deployed on Streamlit Cloud.

## 📋 Table of Contents

- [� **Live Demo**](https://explainable-ai-credit-scoring.streamlit.app/) ⭐
- [�🎯 Project Overview](#-project-overview)
- [✨ Key Features](#-key-features)
- [🏗️ Project Structure](#️-project-structure)
- [⚡ Quick Start](#-quick-start)
- [🔧 Installation](#-installation)
- [📊 Model Performance](#-model-performance)
- [🔍 Explainability Features](#-explainability-features)
- [🌐 Web Dashboard](#-web-dashboard)
- [📚 Documentation](#-documentation)
- [🧪 Testing](#-testing)
- [🤝 Contributing](#-contributing)
- [📄 License](#-license)
- [🙏 Acknowledgments](#-acknowledgments)

## 🎯 Project Overview

This project demonstrates how machine learning can be used responsibly in financial decision-making by providing transparent and interpretable loan approval predictions. The system combines high-performance gradient boosting models with state-of-the-art explainability techniques to ensure both accuracy and transparency.

### 🎓 Educational Goals
- Demonstrate responsible AI practices in financial services
- Showcase model interpretability techniques (SHAP, LIME)
- Implement proper ML pipeline with evaluation and validation
- Create production-ready web application for ML models

### 🌟 **Quick Demo Preview**

<div align="center">

**🚀 [Experience the Live Demo](https://explainable-ai-credit-scoring.streamlit.app/)**

*Interactive web application with real-time predictions and explanations*

</div>

## ✨ Key Features

- **🤖 Advanced ML Models**: XGBoost and LightGBM with hyperparameter optimization
- **🔍 Explainable AI**: SHAP and LIME integration for comprehensive model interpretability
- **⚖️ Imbalanced Data Handling**: SMOTE implementation for dataset balancing
- **🌐 Interactive Dashboard**: Professional Streamlit-based web interface
- **📊 Comprehensive Evaluation**: ROC-AUC optimization with detailed performance metrics
- **🔧 Feature Engineering**: Advanced preprocessing and feature creation pipeline
- **🐳 Docker Support**: Containerized deployment for easy setup
- **🧪 Testing Suite**: Comprehensive unit tests and integration tests

## 🏗️ Project Structure

```
explainable-ai-credit-scoring/
├── 📁 data/                   # Data storage
│   ├── raw/                   # Raw datasets
│   ├── processed/             # Processed datasets
│   └── synthetic/             # Generated synthetic data
├── 📁 src/                    # Source code
│   ├── data/                  # Data processing modules
│   │   ├── generate_data.py   # Synthetic data generation
│   │   └── preprocessing.py   # Data preprocessing pipeline
│   ├── models/                # Model implementations
│   │   ├── train_models.py    # Model training
│   │   └── evaluate_models.py # Model evaluation
│   ├── interpretability/      # Explainability modules
│   │   └── explainer.py       # SHAP and LIME integration
│   └── utils/                 # Utility functions
│       ├── config_loader.py   # Configuration management
│       └── logger.py          # Logging utilities
├── 📁 dashboard/              # Streamlit web application
│   └── app.py                 # Main dashboard application
├── 📁 tests/                  # Unit tests
│   ├── test_preprocessing.py  # Preprocessing tests
│   └── test_models.py         # Model tests
├── 📁 models/                 # Saved model artifacts
├── 📁 config/                 # Configuration files
│   └── config.yaml            # Main configuration
├── 📁 docs/                   # Documentation and visualizations
│   └── DEPLOYMENT.md          # Deployment guide
├── 📁 notebooks/              # Jupyter notebooks for analysis
├── 📄 requirements.txt        # Python dependencies
├── 📄 Makefile               # Build automation
├── 📄 Dockerfile             # Docker configuration
└── 📄 README.md              # This file
```

## 🛠️ Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd explainable-ai-credit-scoring
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## ⚡ Quick Start

### Option 1: Using Makefile (Recommended)
```bash
# Clone the repository
git clone https://github.com/midlaj-muhammed/Explainable-AI-Credit-Scoring-System.git
cd Explainable-AI-Credit-Scoring-System

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Complete setup (install dependencies, generate data, train models)
make setup

# Launch dashboard
make dashboard
```

### Option 2: Manual Setup
```bash
# Clone the repository
git clone https://github.com/midlaj-muhammed/Explainable-AI-Credit-Scoring-System.git
cd Explainable-AI-Credit-Scoring-System

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
make install
# OR: pip install -r requirements.txt

# Generate data and train models
make data
make train
make evaluate

# Launch dashboard
make dashboard
# OR: streamlit run dashboard/app.py
```

### Option 3: Docker
```bash
# Clone the repository
git clone https://github.com/midlaj-muhammed/Explainable-AI-Credit-Scoring-System.git
cd Explainable-AI-Credit-Scoring-System

# Build and run with Docker
make docker-build
make docker-run
```

🌐 **Access the dashboard at:** `http://localhost:8501`

### 🚀 **Or Try the Live Demo**
**[👉 Launch Live Demo](https://explainable-ai-credit-scoring.streamlit.app/)**

No installation required! Experience the full functionality of our Explainable AI system directly in your browser.

## � Installation

### System Requirements
- **Python**: 3.8 or higher
- **Memory**: 4GB+ RAM (recommended for model training)
- **Storage**: 2GB+ free disk space
- **OS**: Windows, macOS, or Linux

### Dependencies
The project uses the following key libraries:
- **ML Models**: XGBoost, LightGBM, scikit-learn
- **Interpretability**: SHAP, LIME
- **Web Framework**: Streamlit
- **Data Processing**: pandas, numpy, imbalanced-learn
- **Visualization**: matplotlib, seaborn, plotly

### Installation Steps
1. **Clone Repository**:
   ```bash
   git clone https://github.com/midlaj-muhammed/Explainable-AI-Credit-Scoring-System.git
   cd Explainable-AI-Credit-Scoring-System
   ```

2. **Create Virtual Environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies**:
   ```bash
   make install
   # OR
   pip install -r requirements.txt
   ```

## �📊 Model Performance

### Performance Metrics
| Model | ROC-AUC | Accuracy | Precision | Recall | F1-Score |
|-------|---------|----------|-----------|--------|----------|
| **LightGBM** | **0.8011** | 0.8515 | 0.5079 | 0.3233 | 0.3951 |
| **XGBoost** | 0.7980 | 0.8530 | 0.5152 | 0.3400 | 0.4096 |

### Key Performance Insights
- **🏆 Best Model**: LightGBM with 80.11% ROC-AUC
- **📈 Primary Metric**: ROC-AUC Score (optimized for imbalanced classification)
- **⚖️ Data Balancing**: SMOTE oversampling (15% → 50% default rate)
- **🔄 Cross-Validation**: 3-fold stratified validation confirms model stability
- **📊 Feature Importance**: Credit score, income, and delinquencies are top predictors

### Performance Visualizations

#### 📈 **ROC Curves Comparison**
![ROC Curves](docs/roc_curves_comparison.png)
*ROC curves comparing XGBoost and LightGBM model performance*

#### 📊 **Model Metrics Comparison**
![Metrics Comparison](docs/metrics_comparison.png)
*Comprehensive comparison of key performance metrics across models*

#### 🎯 **Precision-Recall Curves**
![PR Curves](docs/pr_curves_comparison.png)
*Precision-Recall curves showing model performance on imbalanced data*

## 🔍 Explainability Features

### SHAP (SHapley Additive exPlanations)
- **🌍 Global Interpretability**: Feature importance rankings across the entire dataset
- **🎯 Local Explanations**: Individual prediction breakdowns
- **📊 Visualizations**: Summary plots, waterfall plots, and feature importance charts
- **🌳 Tree Explainer**: Optimized for XGBoost and LightGBM models

### LIME (Local Interpretable Model-agnostic Explanations)
- **🔍 Instance-Level**: Explains individual predictions in detail
- **🎨 Visual Explanations**: Clear feature contribution charts
- **🔄 Model-Agnostic**: Works with any machine learning model
- **📈 Tabular Data**: Specialized for structured/tabular datasets

### Interactive Dashboard Features
- **⚡ Real-time Explanations**: Instant SHAP and LIME explanations for each prediction
- **📊 Comparative Analysis**: Side-by-side model comparison
- **🎛️ Interactive Controls**: Adjust input parameters and see explanation changes
- **📱 Responsive Design**: Works on desktop and mobile devices

### Explainability Visualizations

#### 🌍 **SHAP Summary Plot**
![SHAP Summary](docs/LightGBM_shap_summary.png)
*SHAP summary plot showing global feature importance and impact distribution*

#### 💧 **SHAP Waterfall Plot**
![SHAP Waterfall](docs/LightGBM_shap_waterfall.png)
*SHAP waterfall plot explaining individual prediction with feature contributions*

#### 🔍 **LIME Local Explanations**
![LIME Explanation](docs/LightGBM_lime_explanation.png)
*LIME explanation showing local feature importance for individual predictions*

#### 📊 **Confusion Matrix**
![Confusion Matrix](docs/LightGBM_confusion_matrix.png)
*Model performance visualization showing prediction accuracy breakdown*

## 🌐 Web Dashboard

The Streamlit dashboard provides an intuitive interface for interacting with the credit scoring models:

### Dashboard Features
- **📋 Loan Application Form**: Input borrower details through an intuitive sidebar form
- **🤖 Model Selection**: Choose between XGBoost and LightGBM models
- **⚡ Real-time Predictions**: Get instant loan approval/rejection decisions
- **🔍 Detailed Explanations**: View SHAP and LIME explanations for each prediction
- **📊 Performance Metrics**: Compare model performance and view evaluation results
- **📱 Responsive Design**: Professional UI that works across devices

### Dashboard Screenshots

#### 🏠 **Home Page**
![Dashboard Home](docs/dashboard_home.png)
*Main dashboard interface showing project overview and key metrics*

#### 🔮 **Prediction Interface**
![Prediction Interface](docs/dashboard_prediction.png)
*Interactive loan application form with real-time predictions*

#### 🔍 **SHAP Explanations**
![SHAP Explanations](docs/dashboard_shap.png)
*SHAP waterfall plot showing feature contributions to predictions*

#### 📊 **Model Performance**
![Model Performance](docs/dashboard_performance.png)
*Comprehensive model evaluation metrics and comparisons*

```bash
# Launch the dashboard locally
make dashboard
# OR
streamlit run dashboard/app.py

# Or try the live demo
# https://explainable-ai-credit-scoring.streamlit.app/
```

## � Documentation

- **[📖 Deployment Guide](docs/DEPLOYMENT.md)**: Comprehensive deployment instructions
- **[🔧 API Documentation](docs/API.md)**: API reference (if applicable)
- **[📊 Model Documentation](docs/MODELS.md)**: Detailed model information
- **[🧪 Testing Guide](docs/TESTING.md)**: Testing procedures and guidelines

## � Testing

### Running Tests
```bash
# Run all tests
make test

# Run tests with coverage
make test-coverage

# Run specific test file
python -m pytest tests/test_preprocessing.py -v

# Run integration tests
python run_tests.py
```

### Test Coverage
The project maintains high test coverage for critical components:
- Data preprocessing pipeline
- Model training and evaluation
- Utility functions
- Configuration management

### Continuous Integration
Tests are automatically run on:
- Pull requests
- Main branch commits
- Release tags

## 🤝 Contributing

We welcome contributions from the community! Here's how you can help improve the project:

### How to Contribute

1. **🍴 Fork the Repository**
   ```bash
   git clone https://github.com/midlaj-muhammed/Explainable-AI-Credit-Scoring-System.git
   cd Explainable-AI-Credit-Scoring-System
   ```

2. **🌿 Create a Feature Branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **💻 Make Your Changes**
   - Follow the existing code style and conventions
   - Add tests for new functionality
   - Update documentation as needed

4. **🧪 Test Your Changes**
   ```bash
   make test
   make lint
   ```

5. **📝 Commit Your Changes**
   ```bash
   git add .
   git commit -m "Add: your descriptive commit message"
   ```

6. **🚀 Push and Create Pull Request**
   ```bash
   git push origin feature/your-feature-name
   ```

### Development Setup

```bash
# Clone and setup development environment
git clone https://github.com/midlaj-muhammed/Explainable-AI-Credit-Scoring-System.git
cd Explainable-AI-Credit-Scoring-System

# Setup development environment
make dev-setup

# This will:
# - Install development dependencies
# - Setup pre-commit hooks
# - Configure code formatting
```

### Code Style Guidelines

- **Python Style**: Follow PEP 8 guidelines
- **Code Formatting**: Use `black` for code formatting (`make format`)
- **Linting**: Use `flake8` for linting (`make lint`)
- **Documentation**: Add docstrings for all functions and classes
- **Type Hints**: Use type hints where appropriate

### Testing Requirements

- Write unit tests for new functionality
- Ensure all tests pass before submitting PR
- Maintain or improve test coverage
- Add integration tests for new features

### Reporting Issues

When reporting issues, please include:
- **Environment**: OS, Python version, package versions
- **Steps to Reproduce**: Clear steps to reproduce the issue
- **Expected Behavior**: What you expected to happen
- **Actual Behavior**: What actually happened
- **Screenshots**: If applicable

### Feature Requests

For feature requests, please:
- Check existing issues to avoid duplicates
- Clearly describe the proposed feature
- Explain the use case and benefits
- Consider implementation complexity

## 🔧 Troubleshooting

### Common Issues

#### Installation Issues
```bash
# If you encounter package conflicts
pip install --upgrade pip
pip install -r requirements.txt --force-reinstall

# For M1 Mac users
pip install --no-use-pep517 lightgbm
```

#### Memory Issues
```bash
# Reduce dataset size for testing
# Edit config/config.yaml:
synthetic_data:
  n_samples: 1000  # Reduce from 10000
```

#### Port Already in Use
```bash
# Kill existing Streamlit processes
pkill -f streamlit
# Or use different port
streamlit run dashboard/app.py --server.port 8502
```

#### Model Loading Errors
```bash
# Ensure models are trained
make train

# Check model files exist
ls -la models/
```

### Performance Optimization

- **Memory Usage**: Monitor RAM usage during model training
- **CPU Usage**: Use `n_jobs=-1` for parallel processing
- **Storage**: Clean up temporary files with `make clean`

### Getting Help

- **📖 Documentation**: Check the [docs/](docs/) directory
- **🐛 Issues**: Search existing [GitHub Issues](https://github.com/midlaj-muhammed/Explainable-AI-Credit-Scoring-System/issues)
- **💬 Discussions**: Start a [GitHub Discussion](https://github.com/midlaj-muhammed/Explainable-AI-Credit-Scoring-System/discussions)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

### MIT License Summary

```
MIT License

Copyright (c) 2024 Midlaj Muhammed

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 🙏 Acknowledgments

### Libraries and Frameworks
- **[XGBoost](https://xgboost.readthedocs.io/)** - Gradient boosting framework
- **[LightGBM](https://lightgbm.readthedocs.io/)** - Fast gradient boosting framework
- **[SHAP](https://shap.readthedocs.io/)** - Model explainability library
- **[LIME](https://lime-ml.readthedocs.io/)** - Local interpretable model-agnostic explanations
- **[Streamlit](https://streamlit.io/)** - Web application framework
- **[scikit-learn](https://scikit-learn.org/)** - Machine learning library
- **[imbalanced-learn](https://imbalanced-learn.org/)** - Tools for imbalanced datasets

### Inspiration and References
- **Responsible AI Practices** in financial services
- **Model Interpretability** research and best practices
- **Open Source Community** for tools and libraries

### Contributors
- **[Midlaj Muhammed](https://github.com/midlaj-muhammed)** - Project Creator and Maintainer

*Special thanks to the open-source community for providing the tools and libraries that make this project possible.*

## 📊 Project Status

- **🟢 Active Development**: This project is actively maintained
- **📈 Version**: 1.0.0
- **🐛 Issues**: [Report bugs here](https://github.com/midlaj-muhammed/Explainable-AI-Credit-Scoring-System/issues)
- **💡 Feature Requests**: [Request features here](https://github.com/midlaj-muhammed/Explainable-AI-Credit-Scoring-System/issues)

## 📈 Changelog

### Version 1.0.0 (Current)
- ✅ Initial release with complete functionality
- ✅ XGBoost and LightGBM model implementations
- ✅ SHAP and LIME explainability integration
- ✅ Streamlit dashboard with interactive features
- ✅ Comprehensive testing suite
- ✅ Docker support for easy deployment
- ✅ Complete documentation and deployment guides

### Planned Features (Future Versions)
- 🔄 Real-time model monitoring and drift detection
- 🧪 A/B testing framework for model comparison
- ⚖️ Advanced fairness metrics and bias detection
- 🔗 API endpoints for programmatic access
- 📱 Mobile-responsive dashboard improvements
- 🔐 Authentication and user management
- 📊 Advanced visualization and reporting features

---

<div align="center">

**⭐ If you find this project helpful, please consider giving it a star! ⭐**

**🔗 Connect with the maintainer:**
[![GitHub](https://img.shields.io/badge/GitHub-midlaj--muhammed-blue?style=flat&logo=github)](https://github.com/midlaj-muhammed)

**🌐 [Try the Live Demo](https://explainable-ai-credit-scoring.streamlit.app/) | 📧 [Open an Issue](https://github.com/midlaj-muhammed/Explainable-AI-Credit-Scoring-System/issues) | 💬 [Start a Discussion](https://github.com/midlaj-muhammed/Explainable-AI-Credit-Scoring-System/discussions)**

</div>

---

## 🌟 **Experience the Live Demo**

### 🚀 **[👉 Launch Interactive Demo](https://explainable-ai-credit-scoring.streamlit.app/)**

**No installation required!** Try our Explainable AI Credit Scoring System directly in your browser:

- 📋 **Fill out a loan application** with realistic borrower details
- 🤖 **Choose your model** (XGBoost or LightGBM)
- ⚡ **Get instant predictions** with approval/rejection decisions
- 🔍 **Explore explanations** using SHAP and LIME visualizations
- 📊 **Compare model performance** and view detailed metrics

**Perfect for:**
- 🎓 **Students** learning about explainable AI
- 👩‍💼 **Professionals** exploring responsible AI in finance
- 🔬 **Researchers** studying model interpretability
- 💼 **Decision makers** understanding AI transparency
