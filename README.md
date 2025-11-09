# Online Ad Detection Using Machine Learning and Mixed Data Analysis Methods

## Project Overview

This project implements machine learning models to detect online advertisements using mixed data analysis methods. It combines various techniques including feature selection, dimensionality reduction, and multiple ML algorithms to achieve optimal ad detection performance.

## Project Structure

```

├── data/                      # Data files (not tracked in git)

│   ├── data_train.csv        # Training dataset

│   ├── data_test.csv         # Testing dataset

│   └── processed/            # Processed data files

├── models/                    # Saved model files (not tracked in git)

│   ├── best_model_lgbm.joblib

│   ├── best_model_rf.joblib

│   └── best_model_xgb.joblib

└── predictions/              # Model predictions output

```

## Models Implemented

- LightGBM
- Random Forest
- XGBoost
- Pipeline-based models

## Feature Engineering

- Chi-square feature selection
- Recursive Feature Elimination (RFE)
- Factorial Analysis of Mixed Data (FAMD)
- Standard scaling

## Getting Started

1. Clone this repository
2. Install the required dependencies
3. Run the Jupyter notebook `challenge.ipynb`

## Data Files

The project uses various processed data files:

- X_final_chi2_selected.csv: Features selected using Chi-square method
- X_final_factorial_trasformation.csv: Data transformed using factorial analysis
- X_final_rfe_lr_selected.csv: Features selected using RFE with Logistic Regression
- X_final_rfe_rf_selected.csv: Features selected using RFE with Random Forest

## Model Storage

Trained models are saved in the `models/` directory using joblib format:

- best_model_lgbm.joblib
- best_model_rf.joblib
- best_model_xgb.joblib
- best_model_pipeline.joblib

## Notes

- Model performance metrics and detailed results are stored in models/all_results.joblib
