import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score

# Load dataset
file_path = "/content/Cancer_Data.csv"
df = pd.read_csv(file_path)

# Drop unnecessary columns
df = df.drop(columns=["id", "Unnamed: 32"], errors='ignore')

# Encode target variable
label_encoder = LabelEncoder()
df["diagnosis"] = label_encoder.fit_tran12
sform(df["diagnosis"])  # M=1, B=0

# Split features and target
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Extra Trees Classifier
model = ExtraTreesClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Extra Trees Classifier Accuracy: {accuracy * 100:.2f}%")
