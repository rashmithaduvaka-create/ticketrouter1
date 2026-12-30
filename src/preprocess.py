import re
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data/raw/tickets.csv"
OUTPUT_DIR = ROOT / "data/processed"

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_FILE)
    df["text"] = (df["subject"].fillna("") + " " + df["description"].fillna("")).apply(clean_text)
    
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["queue"]
    )
    
    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)
    print("Preprocessing completed successfully!")

if __name__ == "__main__":
    main()
