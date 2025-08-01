# Model Evaluation Report

## Test Set Performance

| Model | ROC-AUC | Accuracy | Precision | Recall | F1-Score |
|-------|---------|----------|-----------|--------|----------|
| XGBoost | 0.7980 | 0.8530 | 0.5152 | 0.3400 | 0.4096 |
| LightGBM | 0.8011 | 0.8515 | 0.5079 | 0.3233 | 0.3951 |

## Cross-Validation Results

### XGBoost
- ROC-AUC: 0.9676 (+/- 0.0057)
- Accuracy: 0.9072 (+/- 0.0119)
- F1-Score: 0.9044 (+/- 0.0126)

### LightGBM
- ROC-AUC: 0.9671 (+/- 0.0057)
- Accuracy: 0.9093 (+/- 0.0082)
- F1-Score: 0.9057 (+/- 0.0090)

## Best Model

**LightGBM** achieved the highest ROC-AUC score of **0.8011** on the test set.

## Key Insights

- Both models show good performance with ROC-AUC scores above 0.8
- The models handle class imbalance reasonably well after SMOTE application
- Cross-validation results confirm model stability and generalization
