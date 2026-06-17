import pandas as pd
import numpy as np
import os

# =========================================================
# PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_CSV  = os.path.join(BASE_DIR, "tcga.csv")
OUTPUT_CSV = os.path.join(BASE_DIR, "tcga_small_labeled.csv")

# =========================================================
# START
# =========================================================

print("=" * 70)
print("GENEWATCH FULL TCGA PIPELINE (AUTO LABEL + REDUCTION)")
print("=" * 70)

# =========================================================
# LOAD DATA
# =========================================================

print("\n[INFO] Loading dataset...")

df = pd.read_csv(INPUT_CSV, index_col=0)

# =========================================================
# FIX ORIENTATION
# =========================================================

if df.shape[0] > df.shape[1]:
    df = df.T

print(f"\n[INFO] Dataset Shape:")
print(f"Samples : {df.shape[0]}")
print(f"Genes   : {df.shape[1]}")

# =========================================================
# FAST NUMERIC CONVERSION
# =========================================================

print("\n[INFO] Converting to numeric...")

df = df.apply(pd.to_numeric, errors='coerce', axis=0)
df = df.astype(np.float32)

# =========================================================
# HANDLE MISSING VALUES
# =========================================================

print("[INFO] Handling missing values...")

df = df.fillna(df.mean(numeric_only=True))

# =========================================================
# AUTO LABEL EXTRACTION FROM TCGA ID
# =========================================================

print("\n[INFO] Generating labels from TCGA IDs...")

def get_label(tcga_id):
    try:
        sample_type = str(tcga_id).split("-")[3]

        if sample_type.startswith("01"):
            return "TUMOR"
        elif sample_type.startswith("11"):
            return "NORMAL"
        else:
            return np.nan
    except:
        return np.nan

df["label"] = df.index.map(get_label)

# remove unknown samples
df = df.dropna(subset=["label"])

print("\n[INFO] Label distribution:")
print(df["label"].value_counts())

# =========================================================
# VARIANCE-BASED GENE SELECTION
# =========================================================

print("\n[INFO] Selecting top 1000 genes...")

gene_variance = df.drop(columns=["label"]).values.var(axis=0)
gene_variance = pd.Series(gene_variance, index=df.drop(columns=["label"]).columns)

TOP_GENES = 1000

top_genes = gene_variance.nlargest(TOP_GENES).index

# keep only selected genes + label
reduced_df = df[top_genes.tolist() + ["label"]]

# =========================================================
# SAVE OUTPUT
# =========================================================

print("\n[INFO] Saving final dataset...")

reduced_df.to_csv(OUTPUT_CSV)

# =========================================================
# FINAL INFO
# =========================================================

print("\n" + "=" * 70)
print("PIPELINE COMPLETED SUCCESSFULLY")
print("=" * 70)

print(f"\nFinal Shape:")
print(reduced_df.shape)

print(f"\nSaved File:")
print(OUTPUT_CSV)

print("\nREADY FOR TRAINING 🚀")