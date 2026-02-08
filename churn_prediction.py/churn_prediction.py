import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Step 4: Load dataset
data = pd.read_csv("churn_dataset_2000.csv")

# Display first rows
print(data.head())

# Check dataset info
print(data.info())

# Step 5: Data Preprocessing
# Convert categorical columns
label_encoder = LabelEncoder()

for column in data.select_dtypes(include=['object']).columns:
    data[column] = label_encoder.fit_transform(data[column])

print("\nData after encoding:")
print(data.head())

# Step 6: Split Data
X = data.drop("Churn", axis=1)
y = data["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Step 7: Train Model
model = RandomForestClassifier()
model.fit(X_train, y_train)

print("\nModel training completed!")

# Step 8: Evaluate Model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
print(f"Model Accuracy: {accuracy:.4f}")

# Step 9: Feature Importance
importance = model.feature_importances_
features = X.columns

plt.figure(figsize=(10, 6))
plt.barh(features, importance)
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()

