import joblib
import pandas as pd

# Load Random Forest model
model = joblib.load("models/random_forest_model.pkl")

features = [
    "teacher_preparedness",
    "learning_materials",
    "school_infrastructure",
    "school_management",
    "educational_supervision"
]

print("\n======================================")
print(" CURRICULUM IMPLEMENTATION PREDICTION")
print("======================================")
print("Enter scores between 0 and 100.\n")

values = {}

for feature in features:
    while True:
        try:
            score = float(input(f"{feature}: "))

            if 0 <= score <= 100:
                values[feature] = score
                break
            else:
                print("Enter a score between 0 and 100.")

        except ValueError:
            print("Please enter a valid number.")

# Prepare input
new_school = pd.DataFrame([values])

# Predict implementation level
prediction = model.predict(new_school)[0]

print("\n======================================")
print("          PREDICTION RESULT")
print("======================================")

print("Predicted Implementation Level:", prediction)

# Display probabilities
probabilities = model.predict_proba(new_school)[0]

print("\nPrediction probabilities:")

for level, probability in zip(model.classes_, probabilities):
    print(f"{level}: {probability * 100:.2f}%")

print("\nNOTE: Prototype using hypothetical data.")
print("Not a validated assessment of a real school.")
