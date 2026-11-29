# Credit Risk Prediction with Explainable AI

A Jupyter notebook that uses a Random Forest and SHAP to explore credit-risk classification on a public dataset.

## Why

I wanted to understand which inputs drive a tree model's predictions alongside its held-out accuracy.

## What I built

I wrote the notebook to load and encode the data, fit a classifier, and inspect its predictions with a confusion matrix and a SHAP summary plot.

## How it works

1. Load the [German Credit CSV mirror used by the notebook](https://github.com/selva86/datasets/blob/master/GermanCredit.csv). The underlying dataset is Hans Hofmann's [Statlog German Credit Data](https://doi.org/10.24432/C5NC77), with 1,000 rows and 20 input features.
2. One-hot encode categorical variables and hold out 20% of the rows with a fixed random seed.
3. Fit a Random Forest, score the holdout, and use SHAP's tree explainer to visualize feature contributions.

## How to run

Run these commands from the repository root, then execute the notebook cells in order. The data-loading cell fetches the CSV over the internet.

```bash
python -m pip install -r requirements.txt
jupyter lab credit-risk-xai-project.ipynb
```

## Results and limitations

The saved notebook reports **77% accuracy** on one holdout split and shows a global SHAP summary. The notebook has no cross-validation, fairness evaluation, or validation on newer lending data. SHAP describes the fitted model's behavior. This is a learning exercise for model interpretation.

## What I'd do next

Compare a majority-class baseline and logistic regression with stratified cross-validation, report errors by class, and check how feature explanations vary across splits.

## License

TODO-VJ: Confirm the intended code license. The repository currently has no `LICENSE` file.
