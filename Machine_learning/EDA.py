import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

 
# Load Dataset
 

df = pd.read_csv("data/cleaned_data.csv")

print("=" * 60)
print("First 5 Rows")
print(df.head())

print("=" * 60)
print("Dataset Shape")
print(df.shape)

 
# Basic Statistics
 

print("=" * 60)
print("Describe")
print(df.describe())

print("=" * 60)
print("Mean")
print(df.mean(numeric_only=True))

print("=" * 60)
print("Median")
print(df.median(numeric_only=True))

print("=" * 60)
print("Standard Deviation")
print(df.std(numeric_only=True))

print("=" * 60)
print("Minimum")
print(df.min(numeric_only=True))

print("=" * 60)
print("Maximum")
print(df.max(numeric_only=True))

 
# Correlation Matrix
 

correlation = df.corr(numeric_only=True)

print("=" * 60)
print("Correlation Matrix")
print(correlation)

 
# Histograms
 

numeric_columns = df.select_dtypes(include="number").columns

for column in numeric_columns:

    plt.figure(figsize=(8,5))

    plt.hist(df[column], bins=20)

    plt.title(f"Distribution of {column}")

    plt.xlabel(column)

    plt.ylabel("Frequency")

    plt.show()

 
# Box Plot
 

for column in numeric_columns:

    plt.figure(figsize=(7,4))

    plt.boxplot(df[column], vert=True)

    plt.title(f"Box Plot - {column}")

    plt.ylabel(column)

    plt.show()

 
# Scatter Plot
 

if len(numeric_columns) >= 2:

    x = numeric_columns[0]
    y = numeric_columns[1]

    plt.figure(figsize=(8,6))

    plt.scatter(df[x], df[y])

    plt.xlabel(x)

    plt.ylabel(y)

    plt.title(f"{x} vs {y}")

    plt.show()

 
# Heatmap

plt.figure(figsize=(10,8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    linewidths=0.5
)

plt.title("Correlation Heatmap")

plt.show()

# Unique Values
 

print("=" * 60)

for column in df.columns:

    print(column)

    print(df[column].nunique())

    print("-" * 30)

 
# Missing Values
 

print("=" * 60)
print(df.isnull().sum())

print("=" * 60)
print("EDA Finished Successfully")