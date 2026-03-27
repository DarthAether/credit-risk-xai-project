# Credit Risk Prediction with Explainable AI

Credit risk classification using Random Forest with SHAP-based model explainability, built on the German Credit dataset.

## Problem

Credit scoring models need to be both accurate and interpretable — regulators require explanations for loan decisions, and customers deserve transparency about what factors affect their creditworthiness.

## Approach

1. **Preprocessing** — Encode categorical features, handle missing values, normalize continuous variables
2. **Modeling** — Random Forest classifier with stratified cross-validation
3. **Explainability** — SHAP (TreeExplainer) for global feature importance and local prediction explanations

## Results

- Classification on the German Credit dataset (1,000 samples, 20 features)
- SHAP analysis reveals loan amount, duration, and account status as top predictors
- Force plots provide per-applicant explanations suitable for regulatory compliance

## Tech Stack

`Python` `scikit-learn` `SHAP` `pandas` `matplotlib`

## Usage

```bash
pip install -r requirements.txt
jupyter notebook credit-risk-xai-project.ipynb
```

## License

MIT
