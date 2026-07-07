# Titanic Survival Prediction using Logistic Regression

# Import Libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load Dataset
df = pd.read_csv(r"c:\Users\Shaikh Samiya\Downloads\titanic-Dataset.csv")

# Display first 5 rows
print("First 5 Rows of Dataset:")
print(df.head())

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Fill missing values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin column (too many missing values)
df = df.drop("Cabin", axis=1)

# Drop unnecessary columns
df = df.drop(["PassengerId", "Name", "Ticket"], axis=1)

# Convert categorical columns into numbers
encoder = LabelEncoder()

df["Sex"] = encoder.fit_transform(df["Sex"])
df["Embarked"] = encoder.fit_transform(df["Embarked"])

# Features and Target
X = df.drop("Survived", axis=1)
y = df["Survived"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Create Logistic Regression Model
model = LogisticRegression(max_iter=1000)

# Train Model
model.fit(X_train, y_train)

# Make Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Predict New Passenger
# Format:
# Pclass, Sex, Age, SibSp, Parch, Fare, Embarked

new_passenger = pd.DataFrame(
    [[3, 1, 25, 0, 0, 7.25, 2]],
    columns=["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
)

prediction = model.predict(new_passenger)

print("\nPrediction for New Passenger:")
if prediction[0] == 1:
    print("Passenger Survived")
else:
    print("Passenger Did Not Survive")
