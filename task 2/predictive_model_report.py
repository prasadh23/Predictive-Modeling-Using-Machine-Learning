from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "student_data.csv"


def encode_train_test(train_df, test_df):
    """One-hot encode train/test data without learning categories from the test set."""
    train_encoded = pd.get_dummies(train_df, drop_first=False)
    test_encoded = pd.get_dummies(test_df, drop_first=False)
    test_encoded = test_encoded.reindex(columns=train_encoded.columns, fill_value=0)
    return train_encoded, test_encoded


def main():
    df = pd.read_csv(DATA_PATH)

    # -----------------------------
    # REGRESSION: Predict G3
    # -----------------------------
    X_reg = df.drop(columns=["G3"])
    y_reg = df["G3"]

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_reg,
        y_reg,
        test_size=0.2,
        random_state=42,
    )
    X_train, X_test = encode_train_test(X_train_raw, X_test_raw)

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=42,
        ),
    }

    results = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        results[name] = {
            "R2": r2_score(y_test, pred),
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        }

    best_model_name = max(results, key=lambda name: results[name]["R2"])
    best_model = models[best_model_name]
    y_pred = best_model.predict(X_test)

    # -----------------------------
    # CORRELATION HEATMAP
    # -----------------------------
    numeric_df = df.select_dtypes(include=np.number)

    plt.figure(figsize=(12, 8))
    sns.heatmap(
        numeric_df.corr(),
        cmap="coolwarm",
        center=0,
    )
    plt.title("Correlation Heatmap (Numeric Features)")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "correlation_heatmap.png")
    plt.close()

    # -----------------------------
    # FEATURE IMPORTANCE
    # -----------------------------
    rf = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
    )
    rf.fit(X_train, y_train)

    importance = pd.DataFrame(
        {
            "Feature": X_train.columns,
            "Importance": rf.feature_importances_,
        }
    ).sort_values(
        by="Importance",
        ascending=False,
    ).head(15)

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature",
    )
    plt.title("Top 15 Feature Importances")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "feature_importance.png")
    plt.close()

    # -----------------------------
    # ACTUAL VS PREDICTED
    # -----------------------------
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.7)
    plt.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
    )
    plt.xlabel("Actual Grade")
    plt.ylabel("Predicted Grade")
    plt.title("Actual vs Predicted Grades")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "actual_vs_predicted.png")
    plt.close()

    # -----------------------------
    # RESIDUAL PLOT
    # -----------------------------
    residuals = y_test - y_pred

    plt.figure(figsize=(8, 6))
    plt.scatter(y_pred, residuals, alpha=0.7)
    plt.axhline(y=0)
    plt.xlabel("Predicted Values")
    plt.ylabel("Residuals")
    plt.title("Residual Plot")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "residual_plot.png")
    plt.close()

    # -----------------------------
    # CLASSIFICATION
    # -----------------------------
    df_cls = df.copy()
    df_cls["Pass"] = (df_cls["G3"] >= 10).astype(int)

    # Remove G3 because Pass is derived directly from it.
    X_cls = df_cls.drop(columns=["Pass", "G3"])
    y_cls = df_cls["Pass"]

    X_train_c_raw, X_test_c_raw, y_train_c, y_test_c = train_test_split(
        X_cls,
        y_cls,
        test_size=0.2,
        random_state=42,
        stratify=y_cls,
    )
    X_train_c, X_test_c = encode_train_test(X_train_c_raw, X_test_c_raw)

    clf = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
    )
    clf.fit(X_train_c, y_train_c)

    y_pred_c = clf.predict(X_test_c)
    accuracy = accuracy_score(y_test_c, y_pred_c)

    # -----------------------------
    # CONFUSION MATRIX
    # -----------------------------
    cm = confusion_matrix(y_test_c, y_pred_c)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "confusion_matrix.png")
    plt.close()

    # -----------------------------
    # ROC CURVE
    # -----------------------------
    probs = clf.predict_proba(X_test_c)[:, 1]

    fpr, tpr, _ = roc_curve(y_test_c, probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(BASE_DIR / "roc_curve.png")
    plt.close()

    # -----------------------------
    # HTML REPORT
    # -----------------------------
    html = f"""
<!DOCTYPE html>
<html>
<head>
<title>Machine Learning Report</title>
<style>
body {{
font-family: Arial;
margin: 40px;
background: #f4f6f8;
}}
.container {{
background: white;
padding: 30px;
border-radius: 10px;
}}
img {{
max-width: 100%;
margin-top: 15px;
margin-bottom: 15px;
border: 1px solid #ddd;
}}
table {{
border-collapse: collapse;
width: 100%;
}}
th, td {{
border: 1px solid #ddd;
padding: 10px;
text-align: center;
}}
th {{
background: #007acc;
color: white;
}}
</style>
</head>
<body>

<div class="container">

<h1>Student Performance Prediction Report</h1>

<h2>Regression Model Comparison</h2>

<table>
<tr>
<th>Model</th>
<th>R&sup2; Score</th>
<th>MAE</th>
<th>RMSE</th>
</tr>
"""

    for model, metrics in results.items():
        html += f"""
    <tr>
    <td>{model}</td>
    <td>{metrics["R2"]:.4f}</td>
    <td>{metrics["MAE"]:.4f}</td>
    <td>{metrics["RMSE"]:.4f}</td>
    </tr>
    """

    html += f"""
</table>

<h2>Best Regression Model</h2>
<p><b>{best_model_name}</b></p>

<h2>Correlation Heatmap</h2>
<img src="correlation_heatmap.png">
<p>Shows correlations for the numeric fields in the dataset.</p>

<h2>Feature Importance</h2>
<img src="feature_importance.png">
<p>Displays the most influential features used by the Random Forest regressor.</p>

<h2>Actual vs Predicted</h2>
<img src="actual_vs_predicted.png">
<p>Points close to the diagonal line indicate accurate predictions.</p>

<h2>Residual Plot</h2>
<img src="residual_plot.png">
<p>Residuals randomly distributed around zero indicate a good model fit.</p>

<h2>Classification Accuracy</h2>
<p><b>{accuracy:.4f}</b></p>

<h2>Confusion Matrix</h2>
<img src="confusion_matrix.png">
<p>The diagonal cells represent correct predictions. Higher values on the diagonal indicate better performance.</p>

<h2>ROC Curve</h2>
<img src="roc_curve.png">
<p>AUC Score = {roc_auc:.4f}. Values closer to 1 indicate stronger classification performance.</p>

</div>
</body>
</html>
"""

    report_path = BASE_DIR / "ml_report.html"
    report_path.write_text(html, encoding="utf-8")

    print("Report Generated Successfully!")


if __name__ == "__main__":
    main()
