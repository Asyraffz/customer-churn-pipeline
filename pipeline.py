"""End-to-end churn pipeline: extract -> clean -> load (SQLite) -> SQL analysis -> train -> evaluate."""
import sqlite3
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import RocCurveDisplay, classification_report, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
       "master/data/Telco-Customer-Churn.csv")
RAW, DB, OUT = Path("data/telco.csv"), Path("data/churn.db"), Path("results")


def extract() -> pd.DataFrame:
    """Download the data once, then reuse the local copy."""
    if not RAW.exists():
        RAW.parent.mkdir(exist_ok=True)
        pd.read_csv(URL).to_csv(RAW, index=False)
    return pd.read_csv(RAW)


def transform(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates(subset="customerID").copy()
    # Blank TotalCharges belongs to brand-new customers who have not been billed
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df


def load(df: pd.DataFrame) -> None:
    with sqlite3.connect(DB) as con:
        df.to_sql("customers", con, if_exists="replace", index=False)


def analyse() -> pd.DataFrame:
    query = """
        SELECT Contract, COUNT(*) AS customers,
               ROUND(100.0 * AVG(Churn), 1) AS churn_pct,
               ROUND(AVG(MonthlyCharges), 2) AS avg_monthly
        FROM customers GROUP BY Contract ORDER BY churn_pct DESC
    """
    with sqlite3.connect(DB) as con:
        return pd.read_sql(query, con)


def train() -> None:
    with sqlite3.connect(DB) as con:
        df = pd.read_sql("SELECT * FROM customers", con)
    X, y = df.drop(columns=["customerID", "Churn"]), df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    prep = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=42),
    }
    pipes = {n: Pipeline([("prep", prep), ("model", m)]) for n, m in models.items()}
    # Model is chosen by cross-validation on training data; the test set stays unseen
    cv = {n: cross_val_score(p, X_train, y_train, cv=5, scoring="roc_auc").mean()
          for n, p in pipes.items()}
    best = max(cv, key=cv.get)
    model = pipes[best].fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    report = "\n".join(
        [f"CV ROC-AUC {n}: {s:.3f}" for n, s in cv.items()]
        + [f"Selected: {best}", f"Test ROC-AUC: {roc_auc_score(y_test, proba):.3f}", "",
           classification_report(y_test, model.predict(X_test))])
    (OUT / "metrics.txt").write_text(report)
    print(report)
    RocCurveDisplay.from_predictions(y_test, proba, name=best)
    plt.title("Churn model ROC curve (test set)")
    plt.savefig(OUT / "roc_curve.png", dpi=120, bbox_inches="tight")
    joblib.dump(model, OUT / "model.joblib")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    load(transform(extract()))
    summary = analyse()
    summary.to_csv(OUT / "churn_by_contract.csv", index=False)
    print(summary.to_string(index=False), "\n")
    train()


if __name__ == "__main__":
    main()
