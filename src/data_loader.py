from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "titanic.csv"


def load_data() -> pd.DataFrame:
    """Load the raw Titanic dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    return pd.read_csv(DATA_PATH)


if __name__ == "__main__":
    df = load_data()

    print("Dataset loaded successfully!")
    print(f"\nDataset shape: {df.shape}")

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())