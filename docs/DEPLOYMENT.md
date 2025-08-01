# Deployment Guide

This guide provides instructions for deploying the Explainable AI Credit Scoring system in different environments.

## 📋 Prerequisites

- Python 3.8 or higher
- Virtual environment support
- Git (for version control)
- 4GB+ RAM (recommended for model training)
- 2GB+ disk space

## 🚀 Local Development Setup

### 1. Clone Repository
```bash
git clone <repository-url>
cd explainable-ai-credit-scoring
```

### 2. Create Virtual Environment
```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n credit-scoring python=3.9
conda activate credit-scoring
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run Complete Pipeline
```bash
# Generate synthetic data
python src/data/generate_data.py

# Preprocess data
python src/data/preprocessing.py

# Train models
python src/models/train_models.py

# Generate explanations
python src/interpretability/explainer.py

# Evaluate models
python src/models/evaluate_models.py

# Launch dashboard
streamlit run dashboard/app.py
```

## 🐳 Docker Deployment

### 1. Create Dockerfile
```dockerfile
FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p logs data/raw data/processed data/synthetic models docs

# Run the complete pipeline
RUN python src/data/generate_data.py && \
    python src/data/preprocessing.py && \
    python src/models/train_models.py && \
    python src/interpretability/explainer.py && \
    python src/models/evaluate_models.py

# Expose port
EXPOSE 8501

# Health check
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health

# Run Streamlit app
CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### 2. Build and Run Docker Container
```bash
# Build image
docker build -t credit-scoring-app .

# Run container
docker run -p 8501:8501 credit-scoring-app
```

### 3. Docker Compose (Optional)
```yaml
version: '3.8'
services:
  credit-scoring:
    build: .
    ports:
      - "8501:8501"
    environment:
      - STREAMLIT_SERVER_PORT=8501
      - STREAMLIT_SERVER_ADDRESS=0.0.0.0
    volumes:
      - ./logs:/app/logs
    restart: unless-stopped
```

## ☁️ Cloud Deployment

### AWS EC2 Deployment

1. **Launch EC2 Instance**:
   - Instance type: t3.medium or larger
   - OS: Ubuntu 20.04 LTS
   - Security group: Allow inbound traffic on port 8501

2. **Setup on EC2**:
```bash
# Update system
sudo apt update && sudo apt upgrade -y

# Install Python and pip
sudo apt install python3 python3-pip python3-venv git -y

# Clone repository
git clone <repository-url>
cd explainable-ai-credit-scoring

# Setup virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run pipeline
python src/data/generate_data.py
python src/data/preprocessing.py
python src/models/train_models.py
python src/interpretability/explainer.py
python src/models/evaluate_models.py

# Install and configure nginx (optional)
sudo apt install nginx -y

# Create systemd service
sudo nano /etc/systemd/system/credit-scoring.service
```

3. **Systemd Service Configuration**:
```ini
[Unit]
Description=Credit Scoring Streamlit App
After=network.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/home/ubuntu/explainable-ai-credit-scoring
Environment=PATH=/home/ubuntu/explainable-ai-credit-scoring/venv/bin
ExecStart=/home/ubuntu/explainable-ai-credit-scoring/venv/bin/streamlit run dashboard/app.py --server.port=8501 --server.address=0.0.0.0
Restart=always

[Install]
WantedBy=multi-user.target
```

4. **Start Service**:
```bash
sudo systemctl daemon-reload
sudo systemctl enable credit-scoring
sudo systemctl start credit-scoring
```

### Heroku Deployment

1. **Create Heroku App**:
```bash
heroku create your-app-name
```

2. **Create Procfile**:
```
web: streamlit run dashboard/app.py --server.port=$PORT --server.address=0.0.0.0
```

3. **Create setup.sh**:
```bash
mkdir -p ~/.streamlit/
echo "\
[server]\n\
headless = true\n\
port = $PORT\n\
enableCORS = false\n\
\n\
" > ~/.streamlit/config.toml
```

4. **Deploy**:
```bash
git add .
git commit -m "Deploy to Heroku"
git push heroku main
```

### Streamlit Cloud Deployment

1. **Push to GitHub**:
```bash
git add .
git commit -m "Deploy to Streamlit Cloud"
git push origin main
```

2. **Deploy on Streamlit Cloud**:
   - Visit [share.streamlit.io](https://share.streamlit.io)
   - Connect GitHub repository
   - Select `dashboard/app.py` as main file
   - Deploy

## 🔧 Configuration

### Environment Variables
```bash
# Optional configuration
export STREAMLIT_SERVER_PORT=8501
export STREAMLIT_SERVER_ADDRESS=0.0.0.0
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
```

### Streamlit Configuration
Create `.streamlit/config.toml`:
```toml
[server]
port = 8501
address = "0.0.0.0"
headless = true

[browser]
gatherUsageStats = false

[theme]
primaryColor = "#1f77b4"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f0f2f6"
textColor = "#262730"
```

## 🔒 Security Considerations

1. **Authentication**: Add authentication layer for production
2. **HTTPS**: Use SSL/TLS certificates
3. **Rate Limiting**: Implement rate limiting for API endpoints
4. **Input Validation**: Validate all user inputs
5. **Secrets Management**: Use environment variables for sensitive data

## 📊 Monitoring and Logging

### Application Monitoring
```python
# Add to dashboard/app.py
import logging
import time

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/app.log'),
        logging.StreamHandler()
    ]
)

# Log user interactions
@st.cache_data
def log_prediction(input_data, prediction, model_name):
    logging.info(f"Prediction made: {prediction} using {model_name}")
```

### Health Checks
```python
# Add health check endpoint
def health_check():
    try:
        # Check model availability
        models, _, _, _ = load_models_and_data()
        return {"status": "healthy", "models": list(models.keys())}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}
```

## 🚨 Troubleshooting

### Common Issues

1. **Memory Issues**:
   - Reduce model complexity
   - Use model compression techniques
   - Increase system memory

2. **Port Conflicts**:
   - Change port in configuration
   - Kill existing processes: `lsof -ti:8501 | xargs kill -9`

3. **Package Conflicts**:
   - Use fresh virtual environment
   - Pin package versions in requirements.txt

4. **Model Loading Errors**:
   - Ensure models are trained and saved
   - Check file permissions
   - Verify model compatibility

### Performance Optimization

1. **Caching**: Use `@st.cache_data` for expensive operations
2. **Model Optimization**: Use model quantization or pruning
3. **Resource Management**: Monitor CPU and memory usage
4. **CDN**: Use CDN for static assets in production

## 📞 Support

For deployment issues:
1. Check logs in `logs/` directory
2. Verify all dependencies are installed
3. Ensure models are properly trained
4. Check system resources (CPU, memory, disk)

For additional support, please refer to the main README.md or create an issue in the repository.
