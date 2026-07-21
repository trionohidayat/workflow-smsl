import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def main():
    # Mengaktifkan MLflow autolog
    mlflow.autolog()

    print("Memuat dataset preprocessed di MLProject...")
    data_path = "telco-customer_preprocessed.csv"
    df = pd.read_csv(data_path)

    X = df.drop(columns=['Churn'])
    y = df['Churn']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    with mlflow.start_run(run_name="CI_Retraining_Run"):
        print("Melatih model di lingkungan CI...")
        clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        print(f"CI Retraining Selesai! Accuracy: {acc:.4f}, F1-Score: {f1:.4f}")

if __name__ == "__main__":
    main()
