# DATHEON Machine Learning Tasks

A collection of machine-learning and natural-language-processing projects completed as part of the DATH EON tasks. The collection covers supervised regression, imbalanced binary classification, and text sentiment classification.

## Project collection

| Task | Project | Main techniques | Main evaluation |
|---|---|---|---|
| Task 2 | Real Estate Housing Price Prediction | OLS, Ridge (L2), Lasso (L1), feature engineering, cross-validation | RMSE, MAE, R², residual analysis |
| Task 3 | Predictive Customer Churn Classifier | Random Forest, XGBoost, class balancing | ROC-AUC, confusion matrix, classification metrics |
| Task 4 | NLP Sentiment Classification on Customer Reviews | Text preprocessing, TF-IDF, Multinomial Naive Bayes | Accuracy and classification metrics |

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

##Repository structure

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

## Task documentation

See the README inside each task folder for its problem statement, workflow, methods, evaluation criteria, and expected deliverables.
