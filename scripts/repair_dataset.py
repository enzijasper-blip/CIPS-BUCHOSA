from pathlib import Path
import pandas as pd
import numpy as np
import shutil

target = Path("data/processed/CIPS_BUCHOSA_HYPOTHETICAL_DATA.csv")
target.parent.mkdir(parents=True, exist_ok=True)

# Search for existing dataset in project and parent folders
root = Path.cwd().parent.parent
matches = [
    p for p in root.rglob("CIPS_BUCHOSA_HYPOTHETICAL_DATA.csv")
    if p.resolve() != target.resolve()
]

if matches:
    shutil.copy2(matches[0], target)
    print("Existing dataset located and copied:", matches[0])
else:
    print("Dataset not found. Creating a new SYNTHETIC dataset.")

    schools = [
        "BANGWE", "BUHAMA", "BUKOKWA", "SUMWA",
        "ITABULYA", "LUSHAMBA", "BUPANDWA", "ILIGAMBA",
        "IRENZA", "KAFUNZO", "KALEBEZO", "MAGULUKENDA",
        "KASISA", "KATWE", "KAKOBE", "LUGATA",
        "LUHARANYONGA", "MAISOME", "NYAKALIRO", "KOME",
        "NYAKASUNGWA", "MIGUKULAMA", "NYAMADOKE", "NYEHUNGE"
    ]

    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "school_name": schools,
        "teacher_preparedness": rng.integers(30, 96, 24),
        "learning_materials": rng.integers(30, 96, 24),
        "school_infrastructure": rng.integers(30, 96, 24),
        "school_management": rng.integers(30, 96, 24),
        "educational_supervision": rng.integers(30, 96, 24)
    })

    df["implementation_score"] = (
        0.25 * df["teacher_preparedness"]
        + 0.20 * df["learning_materials"]
        + 0.20 * df["school_infrastructure"]
        + 0.20 * df["school_management"]
        + 0.15 * df["educational_supervision"]
    )

    # Three balanced hypothetical classes for prototype testing
    ranks = df["implementation_score"].rank(method="first")
    df["implementation_level"] = pd.qcut(
        ranks, q=3, labels=["Low", "Moderate", "High"]
    ).astype(str)

    df["data_type"] = "SYNTHETIC"

    df.to_csv(target, index=False)

print("\nDATASET READY!")
print("Rows:", len(pd.read_csv(target)))
print("Saved at:", target)
print("\nClass distribution:")
print(pd.read_csv(target)["implementation_level"].value_counts())
