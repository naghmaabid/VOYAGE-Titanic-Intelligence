
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

base_dir = Path(__file__).resolve().parent
df = pd.read_csv(base_dir / "train.csv")

sns.set_theme(style="whitegrid")

plt.figure(figsize=(8, 5))
sns.histplot(df["Age"].dropna(), bins=30, kde=True)
plt.title("Distribution of Passenger Age")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig(base_dir / "age_distribution.png")
plt.close()

plt.figure(figsize=(8, 5))
sns.histplot(df["Fare"].dropna(), bins=30, kde=True)
plt.title("Distribution of Passenger Fare")
plt.xlabel("Fare")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig(base_dir / "fare_distribution.png")
plt.close()

plt.figure(figsize=(8, 5))
sns.barplot(data=df, x="Sex", y="Survived", errorbar=None)
plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.savefig(base_dir / "survival_by_gender.png")
plt.close()

plt.figure(figsize=(8, 5))
sns.barplot(data=df, x="Pclass", y="Survived", errorbar=None)
plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.savefig(base_dir / "survival_by_class.png")
plt.close()

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Embarked", hue="Survived")
plt.title("Survival Count by Embarkation Port")
plt.xlabel("Embarkation Port")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig(base_dir / "survival_by_embarked.png")
plt.close()

print("All five visualizations generated successfully.")
print("Saved in:", base_dir)
