import pandas as pd

# ── CONFIG ───────────────────────────────────────────────
INPUT_FILE = "../data/Breast_Cancer.csv"
LABEL_COL  = "Status"
DROP__COLS = []
# ─────────────────────────────────────────────────────────

df = pd.read_csv(INPUT_FILE)

print("=== ORIGINAL DATASET ===")
print("Shape       :", df.shape)
print("Columns     :", df.columns.tolist())
print("Missing vals:\n", df.isnull().sum())

# ── Step 1: Rename label column to 'target' ──────────────
df = df.rename(columns={LABEL_COL: "target"})

# ── Step 2: Encode text columns to numbers ───────────────
# These columns have text like "Yes/No", "Male/Female" etc.
text_columns = [
    "Race",
    "Marital Status",
    "T Stage ",
    "N Stage",
    "6th Stage",
    "differentiate",
    "Grade",
    "A Stage",
    "Estrogen Status",
    "Progesterone Status",
]

print("\n=== ENCODING TEXT COLUMNS ===")
for col in text_columns:
    if col in df.columns:
        unique_vals = df[col].unique()
        print(f"{col}: {unique_vals}")
        df[col] = pd.Categorical(df[col]).codes
        # codes converts text to numbers: 0, 1, 2 etc.

# ── Step 3: Encode target column ─────────────────────────
print("\nTarget unique values:", df["target"].unique())
df["target"] = pd.Categorical(df["target"]).codes
print("Target after encoding:", df["target"].unique())

# ── Step 4: Keep numeric columns only ────────────────────
df = df.select_dtypes(include=["number"])

# ── Step 5: Drop missing rows ─────────────────────────────
before = len(df)
df = df.dropna()
print(f"\nDropped {before - len(df)} rows with missing values.")

# ── Step 6: Save clean file ───────────────────────────────
out = INPUT_FILE.replace(".csv", "_clean.csv")
df.to_csv(out, index=False)

print("\n=== CLEAN DATASET ===")
print("Shape   :", df.shape)
print("Columns :", df.columns.tolist())
print("Target counts:\n", df["target"].value_counts())
print(f"\n[SAVED] → {out}")
print("\nREADY TO TRAIN!")