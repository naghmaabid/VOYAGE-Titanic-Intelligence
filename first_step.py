
import sys
import pandas as pd
import numpy as np

print("Python Path:", sys.executable)
print("Pandas Version:", pd.__version__)
print("NumPy Version:", np.__version__)

df = pd.read_csv("train.csv")

print("\nFirst Five Rows of Titanic Dataset:")
print(df.head())
