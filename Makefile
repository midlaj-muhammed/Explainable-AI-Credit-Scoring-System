# Makefile for Explainable AI Credit Scoring System

.PHONY: help install install-dev test test-coverage run clean lint format setup data train evaluate dashboard docker-build docker-run

# Default target
help:
	@echo "Available commands:"
	@echo "  install      - Install production dependencies"
	@echo "  install-dev  - Install development dependencies"
	@echo "  setup        - Complete project setup (install + data + train)"
	@echo "  data         - Generate synthetic dataset"
	@echo "  train        - Train machine learning models"
	@echo "  evaluate     - Evaluate models and generate reports"
	@echo "  dashboard    - Launch Streamlit dashboard"
	@echo "  test         - Run unit tests"
	@echo "  test-coverage- Run tests with coverage report"
	@echo "  lint         - Run code linting"
	@echo "  format       - Format code with black"
	@echo "  clean        - Clean up generated files"
	@echo "  docker-build - Build Docker image"
	@echo "  docker-run   - Run Docker container"

# Installation targets
install:
	@echo "Installing production dependencies..."
	pip install -r requirements.txt

install-dev: install
	@echo "Installing development dependencies..."
	pip install pytest pytest-cov black flake8 pre-commit

# Setup targets
setup: install data train evaluate
	@echo "Project setup complete!"

data:
	@echo "Generating synthetic dataset..."
	python src/data/generate_data.py
	python src/data/preprocessing.py

train:
	@echo "Training machine learning models..."
	python src/models/train_models.py

evaluate:
	@echo "Evaluating models and generating explanations..."
	python src/interpretability/explainer.py
	python src/models/evaluate_models.py

# Application targets
dashboard:
	@echo "Starting Streamlit dashboard..."
	@echo "Dashboard will be available at http://localhost:8501"
	streamlit run dashboard/app.py

run: dashboard

# Testing targets
test:
	@echo "Running unit tests..."
	python -m pytest tests/ -v

test-coverage:
	@echo "Running tests with coverage..."
	python -m pytest tests/ -v --cov=src --cov-report=html --cov-report=term-missing

# Code quality targets
lint:
	@echo "Running code linting..."
	flake8 src/ tests/ dashboard/ --max-line-length=100 --ignore=E203,W503

format:
	@echo "Formatting code with black..."
	black src/ tests/ dashboard/ --line-length=100

# Cleanup targets
clean:
	@echo "Cleaning up generated files..."
	rm -rf __pycache__/
	rm -rf .pytest_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete

clean-data:
	@echo "Cleaning generated data and models..."
	rm -rf data/processed/*
	rm -rf data/synthetic/*
	rm -rf models/*.joblib
	rm -rf docs/*.png

clean-all: clean clean-data

# Docker targets
docker-build:
	@echo "Building Docker image..."
	docker build -t explainable-ai-credit-scoring .

docker-run:
	@echo "Running Docker container..."
	@echo "Dashboard will be available at http://localhost:8501"
	docker run -p 8501:8501 explainable-ai-credit-scoring

# Development targets
dev-setup: install-dev
	@echo "Setting up development environment..."
	pre-commit install

# CI/CD targets
ci-test: install-dev test lint
	@echo "CI tests completed successfully!"

# Quick start for new users
quickstart: setup dashboard
	@echo "Quick start completed! Dashboard is running at http://localhost:8501"
