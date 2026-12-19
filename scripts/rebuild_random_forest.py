import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("data/processed/CIPS_BUCHOSA_HYPOTHETICAL_DATA.csv")

features = [
    "teacher_preparedness",
    "learning_materials",
    "school_infrastructure",
    "school_management",
    "educational_supervision"
]

X = df[features]
y = df["implementation_level"]

# Train model using all available hypothetical records
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=3,
    random_state=42,
    class_weight="balanced"
)

model.fit(X, y)

# Save model
Path("models").mkdir(exist_ok=True)
joblib.dump(model, "models/random_forest_model.pkl")

print("SUCCESS: RANDOM FOREST MODEL CREATED AND SAVED!")
print("Location: models/random_forest_model.pkl")
