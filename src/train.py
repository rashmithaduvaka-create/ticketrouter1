import mlflow
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/processed"
MODEL_DIR = ROOT / "models"

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load datasets
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    
    # Vectorize text
    vectorizer = TfidfVectorizer(max_features=1000)
    X_train = vectorizer.fit_transform(train_df["text"])
    X_test = vectorizer.transform(test_df["text"])
    y_train = train_df["queue"]
    y_test = test_df["queue"]
    
    # Set up MLflow tracking
    mlflow.set_tracking_uri("sqlite:////content/drive/MyDrive/TicketRouter-FDE/mlflow/mlflow.db")
    mlflow.set_experiment("ticket-router")
    
    with mlflow.start_run():
        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)
        
        # Evaluate
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        
        # Log params & metrics
        mlflow.log_param("max_features", 1000)
        mlflow.log_metric("accuracy", acc)
        mlflow.sklearn.log_model(model, "model")
        
        print(f"Training complete! Test accuracy: {acc:.4f}")

if __name__ == "__main__":
    main()
