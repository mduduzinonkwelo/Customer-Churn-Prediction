import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

# Load dataset
df = pd.read_csv("../data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Encode target column
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# One-hot encode categorical variables
df = pd.get_dummies(df.drop(columns=["customerID"]), drop_first=True)

# Features and labels
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale numeric features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train RandomForest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
print("📊 Classification Report:\n")
print(classification_report(y_test, model.predict(X_test)))

# Save model + scaler
joblib.dump(model, "../model/churn_model.pkl")
joblib.dump(scaler, "../model/scaler.pkl")

print("\nModel and scaler saved in '../model/'")
