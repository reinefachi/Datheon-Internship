# Task 3: Predictive Customer Churn Classifier

## Overview

This project builds classification models to predict whether a telecommunications customer is likely to discontinue a subscription. It uses customer subscription records and compares Random Forest and XGBoost classifiers, with particular attention to class imbalance and ROC-AUC performance.

## Problem statement

Train an ensemble machine-learning model to predict customer churn from telecommunications customer records. The task requires preprocessing categorical variables, handling missing or incorrectly typed values, addressing class imbalance, training classification models, and evaluating their ability to distinguish customers who churn from those who stay.

## Objectives

- Load and inspect the Telco Customer Churn dataset.
- Prepare numerical and categorical features.
- Convert `TotalCharges` to a numeric data type where required and handle missing values.
- Encode categorical variables using One-Hot Encoding.
- Examine the target-class distribution.
- Address class imbalance using SMOTE or class weighting, as appropriate.
- Train Random Forest and XGBoost classifiers.
- Use cross-validation to assess model stability.
- Evaluate the models using ROC-AUC and other classification metrics.
- Identify the most influential features.

## Dataset

**Dataset:** Telco Customer Churn dataset.

The data contains customer account, service, contract, billing, and demographic information. The target represents whether a customer churned. Check the dataset's actual target labels and column names before applying the notebook code.

## Methodology

1. **Load the data:** Read the Telco Customer Churn dataset and inspect its dimensions, columns, data types, and sample records.
2. **Clean the data:** Check for duplicates and missing values. Convert `TotalCharges` to numeric, coercing invalid entries to missing values before imputing or handling them.
3. **Explore the target:** Count churn and non-churn records and visualise the class distribution.
4. **Prepare features:** Separate the target from predictors. Identify numerical and categorical columns.
5. **Preprocess:** Impute missing values as needed and apply One-Hot Encoding to categorical features. Use a preprocessing pipeline.
6. **Split the data:** Create stratified training and test sets so the class proportions are reasonably maintained.
7. **Handle imbalance:** Apply SMOTE to the training data only, or use an appropriate class-weighting method. Do not resample the test set.
8. **Train models:** Fit a Random Forest classifier and an XGBoost classifier.
9. **Validate and tune:** Use cross-validation and suitable hyperparameter search to compare model performance.
10. **Evaluate:** Generate ROC curves and ROC-AUC scores, along with a confusion matrix, precision, recall, F1-score, and a classification report.
11. **Interpret:** Extract and visualise the ten most influential features where supported by the selected model.

## Models and class-imbalance methods

- **Random Forest:** An ensemble of decision trees whose predictions are combined to improve generalisation.
- **XGBoost:** A gradient-boosting method that builds trees sequentially to improve predictive performance.
- **SMOTE:** Creates synthetic minority-class examples. It should be applied only to training data and within a suitable modelling workflow.
- **Class weighting:** Gives greater importance to errors on the minority class without generating synthetic observations.

Choose either SMOTE or class weighting based on the modelling design. Avoid applying both automatically without a clear reason.

## Evaluation metrics

- **ROC-AUC:** Measures how well the classifier ranks churn cases above non-churn cases across classification thresholds.
- **Accuracy:** The proportion of all predictions that are correct. It can be misleading when classes are imbalanced.
- **Precision:** Of customers predicted to churn, the proportion who actually churned.
- **Recall:** Of customers who actually churned, the proportion correctly identified.
- **F1-score:** The harmonic mean of precision and recall.
- **Confusion matrix:** Summarises true positives, true negatives, false positives, and false negatives.

The task description sets ROC-AUC above 80% as a target. This is an intended benchmark, not a guaranteed result. Report the actual score obtained.

## Visualisations and analysis

Include, where applicable:

- Churn class-distribution chart.
- ROC curves for the trained classifiers.
- Confusion matrix for the selected model.
- Model performance comparison.
- Feature-importance bar chart showing the top ten features.

## Tools and libraries

- Python
- pandas and NumPy
- Matplotlib and Seaborn
- scikit-learn
- XGBoost (`xgboost`)
- imbalanced-learn (`imblearn`) if using SMOTE
- Jupyter Notebook

Install the main packages if needed:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn
```

## Running the notebook

1. Open the Task 3 notebook in Jupyter Notebook or JupyterLab.
2. Put the Telco Customer Churn dataset in the path expected by the notebook, or update the dataset-loading cell.
3. Install the required libraries in the same Python environment used by the notebook.
4. Restart the kernel after installing packages.
5. Run the notebook cells in order.

### Anaconda environment tip

If Jupyter reports `ModuleNotFoundError: No module named 'xgboost'`, install XGBoost into the active environment. In Anaconda Prompt, activate the environment used by Jupyter and run:

```bash
conda install -c conda-forge xgboost
```

Alternatively:

```bash
pip install xgboost
```

Then restart the Jupyter kernel and confirm that the notebook is using that same environment.

## Expected deliverable

A Jupyter Notebook showing the churn-prediction workflow, ROC curve, confusion matrix, classification metrics, and a feature-importance bar chart.

## Important implementation notes

- Split the data before applying SMOTE.
- Apply SMOTE only to training data; never resample validation or test data.
- Use stratified splitting and appropriate cross-validation.
- Avoid data leakage by keeping preprocessing and resampling inside the training pipeline.
- Do not rely on accuracy alone when evaluating an imbalanced classification problem.
- Explain the practical meaning of false positives and false negatives for customer-retention decisions.
