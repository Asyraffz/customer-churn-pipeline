# Customer Churn Prediction Pipeline

An end-to-end project that takes raw telecom customer data through ETL, SQL analysis and machine learning to predict which customers are likely to leave.

`Extract (CSV) → Transform (pandas) → Load (SQLite) → Analyse (SQL) → Train (scikit-learn) → Evaluate`

## Results
| Metric (test set, 1,409 customers) | Value |
|---|---|
| ROC-AUC | 0.842 |
| Accuracy | 0.81 |
| Precision (churners) | 0.66 |
| Recall (churners) | 0.56 |

![ROC curve](results/roc_curve.png)

## Business insight
| Contract | Customers | Churn rate |
|---|---|---|
| Month-to-month | 3,875 | 42.7% |
| One year | 1,473 | 11.3% |
| Two year | 1,695 | 2.8% |

Month-to-month customers churn far more often, so they are a sensible target for retention offers. This is a correlation, so an offer should be A/B tested first.

## Run it
```bash
pip install -r requirements.txt
python pipeline.py
```

## Design decisions
- Preprocessing lives inside the scikit-learn pipeline, which prevents data leakage.
- The model is chosen by 5-fold cross-validation; the test set is used only for the final score.
- Logistic Regression matched Random Forest (CV ROC-AUC 0.846 each) and was selected. It is also easier to explain.

## Next steps
- Tune the decision threshold to catch more churners
- Serve predictions with FastAPI
- Schedule the pipeline and add tests

## Data
[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d), a public sample dataset.
