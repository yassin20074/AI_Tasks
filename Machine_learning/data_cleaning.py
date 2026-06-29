import pandas as pd
import numpy as np

 
# Load Dataset
 

df = pd.read_csv("data/data.csv")

print("=" * 50)
print("First 5 Rows")
print(df.head())

print("=" * 50)
print("Last 5 Rows")
print(df.tail())

print("=" * 50)
print("Dataset Info")
print(df.info())

print("=" * 50)
print("Describe")
print(df.describe())

print("=" * 50)
print("Shape")
print(df.shape)

 
# Missing Values
 

print("=" * 50)
print("Missing Values")

print(df.isnull().sum())

# Numeric Columns
numeric_columns = df.select_dtypes(include=np.number).columns

for col in numeric_columns:
    df[col] = df[col].fillna(df[col].median())

# Categorical Columns
categorical_columns = df.select_dtypes(include="object").columns

for col in categorical_columns:
    df[col] = df[col].fillna(df[col].mode()[0])

print("=" * 50)
print("Missing Values After Cleaning")

print(df.isnull().sum())

 
# Remove Duplicate Rows
 

print("=" * 50)
print("Duplicates Before")

print(df.duplicated().sum())

df = df.drop_duplicates()

print("=" * 50)
print("Duplicates After")

print(df.duplicated().sum())

 
# Fix Data Types
 

print("=" * 50)
print("Data Types Before")

print(df.dtypes)

# Example
if "Age" in df.columns:
    df["Age"] = df["Age"].astype(int)

if "Salary" in df.columns:
    df["Salary"] = df["Salary"].astype(float)

if "Date" in df.columns:
    df["Date"] = pd.to_datetime(df["Date"])

print("=" * 50)
print("Data Types After")

print(df.dtypes)

 
# Remove Outliers (IQR)
 

print("=" * 50)
print("Removing Outliers")

for col in numeric_columns:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df = df[
        (df[col] >= lower) &
        (df[col] <= upper)
    ]

print("=" * 50)
print("Shape After Removing Outliers")

print(df.shape)

 
# Save Clean Dataset
 
df.to_csv(
    "data/cleaned_data.csv",
    index=False
)

print("=" * 50)
print("Cleaning Finished Successfully")