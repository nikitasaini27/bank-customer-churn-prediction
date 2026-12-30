from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

DATA_FILE = RAW_DIR / "European_Bank.csv"
TARGET = "Exited"
DROP_COLS = ["Year", "CustomerId", "Surname"]
CATEGORICAL_COLS = ["Geography", "Gender"]
RANDOM_STATE = 42
TEST_SIZE = 0.2