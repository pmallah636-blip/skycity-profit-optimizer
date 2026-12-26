"""Stage 0: raw -> processed. Usage: python make_data.py"""
from src.cleaning import run
if __name__ == "__main__":
    df, rep = run(); print(f"clean rows={len(df)} cols={df.shape[1]}  -> data/processed/")
