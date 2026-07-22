import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# Load dataset
df = pd.read_csv("data/titanic.csv")


# Remove unnecessary columns
df = df.drop(
    [
        "PassengerId",
        "Name",
        "Ticket",
        "Cabin"
    ],
    axis=1
)


# Handle missing values
df["Age"] = df["Age"].fillna(
    df["Age"].median()
)

df["Embarked"] = df["Embarked"].fillna(
    df["Embarked"].mode()[0]
)


# Convert categorical variables
df = pd.get_dummies(
    df,
    columns=[
        "Sex",
        "Embarked"
    ],
    drop_first=True
)


# Split features and target
X = df.drop(
    "Survived",
    axis=1
)

y = df["Survived"]


# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Train model
model = LogisticRegression(
    max_iter=1000
)

model.fit(
    X_train,
    y_train
)


# Prediction
y_pred = model.predict(
    X_test
)


# Evaluation
accuracy = accuracy_score(
    y_test,
    y_pred
)

print(
    "Accuracy:",
    accuracy
)

print(
    classification_report(
        y_test,
        y_pred
    )
)
