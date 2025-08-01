"""
Test runner script for the Explainable AI Credit Scoring system.
"""

import subprocess
import sys
import os
from pathlib import Path


def run_tests():
    """Run all tests and generate coverage report."""
    print("🧪 Running Explainable AI Credit Scoring Tests")
    print("=" * 50)
    
    # Check if pytest is installed
    try:
        import pytest
        import pytest_cov
    except ImportError:
        print("❌ pytest and pytest-cov are required. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pytest", "pytest-cov"])
        import pytest
        import pytest_cov
    
    # Set up test environment
    test_dir = Path("tests")
    if not test_dir.exists():
        print("❌ Tests directory not found!")
        return False
    
    # Run tests with coverage
    print("\n🔍 Running unit tests with coverage...")
    
    test_args = [
        "tests/",
        "-v",
        "--cov=src",
        "--cov-report=html:htmlcov",
        "--cov-report=term-missing",
        "--cov-fail-under=70"
    ]
    
    try:
        result = pytest.main(test_args)
        
        if result == 0:
            print("\n✅ All tests passed!")
            print("\n📊 Coverage report generated in 'htmlcov/' directory")
            return True
        else:
            print("\n❌ Some tests failed!")
            return False
            
    except Exception as e:
        print(f"\n❌ Error running tests: {e}")
        return False


def run_integration_tests():
    """Run integration tests for the complete pipeline."""
    print("\n🔗 Running integration tests...")
    
    try:
        # Test data generation
        print("Testing data generation...")
        result = subprocess.run([
            sys.executable, "src/data/generate_data.py"
        ], capture_output=True, text=True, timeout=60)
        
        if result.returncode != 0:
            print(f"❌ Data generation failed: {result.stderr}")
            return False
        
        # Test preprocessing
        print("Testing preprocessing...")
        result = subprocess.run([
            sys.executable, "src/data/preprocessing.py"
        ], capture_output=True, text=True, timeout=120)
        
        if result.returncode != 0:
            print(f"❌ Preprocessing failed: {result.stderr}")
            return False
        
        # Test model training
        print("Testing model training...")
        result = subprocess.run([
            sys.executable, "src/models/train_models.py"
        ], capture_output=True, text=True, timeout=300)
        
        if result.returncode != 0:
            print(f"❌ Model training failed: {result.stderr}")
            return False
        
        print("✅ Integration tests passed!")
        return True
        
    except subprocess.TimeoutExpired:
        print("❌ Integration tests timed out!")
        return False
    except Exception as e:
        print(f"❌ Integration tests failed: {e}")
        return False


def check_code_quality():
    """Check code quality using flake8."""
    print("\n🔍 Checking code quality...")
    
    try:
        # Install flake8 if not available
        try:
            import flake8
        except ImportError:
            print("Installing flake8...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "flake8"])
        
        # Run flake8
        result = subprocess.run([
            sys.executable, "-m", "flake8", "src/", "tests/", "dashboard/",
            "--max-line-length=100",
            "--ignore=E203,W503"
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ Code quality checks passed!")
            return True
        else:
            print("❌ Code quality issues found:")
            print(result.stdout)
            return False
            
    except Exception as e:
        print(f"❌ Code quality check failed: {e}")
        return False


def main():
    """Main test runner function."""
    print("🚀 Starting comprehensive test suite...")
    
    # Change to project directory
    project_root = Path(__file__).parent
    os.chdir(project_root)
    
    # Track results
    results = {
        'unit_tests': False,
        'integration_tests': False,
        'code_quality': False
    }
    
    # Run unit tests
    results['unit_tests'] = run_tests()
    
    # Run integration tests (only if unit tests pass)
    if results['unit_tests']:
        results['integration_tests'] = run_integration_tests()
    else:
        print("\n⚠️  Skipping integration tests due to unit test failures")
    
    # Check code quality
    results['code_quality'] = check_code_quality()
    
    # Summary
    print("\n" + "=" * 50)
    print("📋 TEST SUMMARY")
    print("=" * 50)
    
    for test_type, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_type.replace('_', ' ').title()}: {status}")
    
    all_passed = all(results.values())
    
    if all_passed:
        print("\n🎉 All tests passed! The system is ready for deployment.")
        return 0
    else:
        print("\n⚠️  Some tests failed. Please review and fix issues before deployment.")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
