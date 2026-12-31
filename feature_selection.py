print("Feature Selection Stage Started")

import pandas as pd

df = pd.read_csv("train.csv")

print("Dataset Loaded Successfully")
print("Dataset Shape:", df.shape)

print("Selected Features:")
print(["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"])

print("Target Variable: Survived")