
import pandas as pd

df = pd.read_csv("train.csv")

print("Original Dataset Shape:", df.shape)

print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

df["Age"] = df["Age"].fillna(df["Age"].median())

df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

df["Fare"] = df["Fare"].fillna(df["Fare"].median())

df = df.drop(columns=["Cabin"])

df = df.drop_duplicates()

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nDuplicate Records After Cleaning:")
print(df.duplicated().sum())

print("\nCleaned Dataset Shape:")
print(df.shape)

print("\nCleaned Dataset Preview:")
print(df.head())
