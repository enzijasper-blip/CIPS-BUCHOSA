
# =====================================================
# CIPS_BUCHOSA - EXPLORATORY DATA ANALYSIS
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load dataset
df = pd.read_csv(
    "data/processed/CIPS_BUCHOSA_HYPOTHETICAL_DATA.csv"
)

# Output folders
output = Path("outputs")
graphs = output / "graphs"
tables = output / "tables"

graphs.mkdir(parents=True, exist_ok=True)
tables.mkdir(parents=True, exist_ok=True)

# 1. Dataset overview
print("\n===== DATASET OVERVIEW =====")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])
print(df.head())

# 2. Data information
print("\n===== DATA TYPES =====")
print(df.info())

# 3. Descriptive statistics
print("\n===== DESCRIPTIVE STATISTICS =====")
print(df.describe())

df.describe().to_csv(
    tables / "descriptive_statistics.csv"
)

# 4. Missing values
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# 5. Implementation level distribution
print("\n===== IMPLEMENTATION LEVEL =====")
print(df["implementation_level"].value_counts())

# 6. Average scores
variables = [
    "teacher_preparedness",
    "learning_materials",
    "school_infrastructure",
    "school_management",
    "educational_supervision"
]

print("\n===== AVERAGE SCORES =====")
print(df[variables].mean())

# 7. Implementation level graph
plt.figure(figsize=(8, 5))
sns.countplot(
    data=df,
    x="implementation_level",
    order=["Low", "Moderate", "High"]
)
plt.title("Curriculum Implementation Levels")
plt.xlabel("Implementation Level")
plt.ylabel("Number of Schools")
plt.tight_layout()
plt.savefig(graphs / "implementation_levels.png")
plt.close()

# 8. Average performance graph
plt.figure(figsize=(10, 6))
df[variables].mean().plot(kind="bar")
plt.title("Average Curriculum Implementation Factors")
plt.ylabel("Average Score")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig(graphs / "average_factor_scores.png")
plt.close()

# 9. Correlation heatmap
plt.figure(figsize=(9, 7))
sns.heatmap(
    df[variables + ["implementation_score"]].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Between Implementation Factors")
plt.tight_layout()
plt.savefig(graphs / "correlation_heatmap.png")
plt.close()

# 10. Save school-level results
df.to_csv(tables / "school_level_analysis.csv", index=False)

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Graphs saved in:", graphs)
print("Tables saved in:", tables)


