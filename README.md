//Titanic Survival Prediction using Logistic Regression

A machine learning project that predicts whether a passenger survived the Titanic disaster using Logistic Regression.

// Project Overview

This project demonstrates the complete machine learning workflow:

- Data loading
- Data cleaning
- Exploratory Data Analysis
- Feature engineering
- Model training
- Model evaluation

// Dataset

Titanic dataset containing passenger information:

- Passenger class
- Age
- Gender
- Fare
- Family information
- Embark location

Target:

- `Survived`
    - 0 → Did not survive
    - 1 → Survived

// Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

// Machine Learning Model

// Logistic Regression

Logistic Regression was used as a binary classification model.

// Workflow

// 1. Data Cleaning

Performed:

- Removed unnecessary columns:
    - PassengerId
    - Name
    - Ticket
    - Cabin

- Filled missing values:
    - Age → Median value
    - Embarked → Most frequent category

// 2. Feature Engineering

Converted categorical variables using One Hot Encoding:

- Sex
- Embarked

// 3. Model Training

Split data:

- Training set: 80%
- Testing set: 20%

