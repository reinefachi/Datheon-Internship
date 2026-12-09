# DATHEON Machine Learning Tasks

A collection of machine-learning and natural-language-processing projects completed as part of the DATH EON tasks. The collection covers supervised regression, imbalanced binary classification, and text sentiment classification.

## Project collection

| Task | Project | Main techniques | Main evaluation |
|---|---|---|---|
| Task 2 | Real Estate Housing Price Prediction | OLS, Ridge (L2), Lasso (L1), feature engineering, cross-validation | RMSE, MAE, R², residual analysis |
| Task 3 | Predictive Customer Churn Classifier | Random Forest, XGBoost, class balancing | ROC-AUC, confusion matrix, classification metrics |
| Task 4 | NLP Sentiment Classification on Customer Reviews | Text preprocessing, TF-IDF, Multinomial Naive Bayes | Accuracy and classification metrics |

> **Note:** Task 1 is not included in this documentation because its title and requirements were not present in the supplied screenshots.

## Objectives

- Apply suitable machine-learning methods to practical prediction problems.
- Prepare data through cleaning, transformation, and feature engineering.
- Train and compare models using appropriate evaluation metrics.
- Interpret model performance and communicate findings with visualisations.
- Organise each task as a reproducible Jupyter Notebook project.

## Tools and technologies

- Python
- Jupyter Notebook
- pandas and NumPy for data handling
- Matplotlib and Seaborn for visualisation
- scikit-learn for preprocessing, model development, validation, and evaluation
- XGBoost for Task 3
- NLTK or spaCy for optional text-processing support in Task 4

## Suggested repository structure

```text
DATH-EON-Tasks/
├── README.md
├── Task-2-Housing-Price-Prediction/
│   ├── README.md
│   └── task_2_housing_price_prediction.ipynb
├── Task-3-Customer-Churn/
│   ├── README.md
│   └── task_3_customer_churn.ipynb
└── Task-4-Sentiment-Classification/
    ├── README.md
    └── task_4_sentiment_classification.ipynb
```

Add the relevant dataset files to each task folder if the dataset licence and file size permit. Otherwise, document where the dataset can be obtained and how it should be loaded.

## How to use the projects

1. Install Python and Jupyter Notebook, or use Anaconda.
2. Clone or download this repository.
3. Open the folder in Jupyter Notebook or JupyterLab.
4. Install any missing packages required by the notebook.
5. Place the relevant dataset in the location specified in the notebook.
6. Open the task notebook and run the cells in order.

Example package installation:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost nltk
```

If you use Anaconda:

```bash
conda install pandas numpy matplotlib seaborn scikit-learn jupyter
pip install xgboost nltk
```

Restart the notebook kernel after installing packages. Make sure the notebook is using the same Python environment in which the packages were installed.

## Reproducibility and responsible use

- Keep a fixed random seed where appropriate so experiments can be repeated.
- Fit preprocessing steps using training data only; apply the fitted transformations to validation and test data.
- Avoid data leakage when splitting data, scaling features, imputing missing values, or balancing classes.
- Report the metrics produced by the notebook rather than inserting assumed or target values.
- Treat model predictions as decision-support outputs, not guaranteed outcomes.

## Task documentation

See the README inside each task folder for its problem statement, workflow, methods, evaluation criteria, and expected deliverables.
