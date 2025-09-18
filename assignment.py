# Analyzing Data with Pandas and Visualizing Results with Matplotlib

# ----------------------------
# Task 1: Load and Explore Data
# ----------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load dataset (Iris dataset)
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df["species"] = iris.target
df["species"] = df["species"].map({0: "setosa", 1: "versicolor", 2: "virginica"})

# Display first few rows
print("First 5 rows:")
print(df.head())

# Check data types and missing values
print("\nInfo:")
print(df.info())
print("\nMissing values:")
print(df.isnull().sum())

# Clean dataset (not needed here since Iris has no missing values,
# but here's how you could handle them)
df = df.dropna()   # or df.fillna(value=0, inplace=True)

# ----------------------------
# Task 2: Basic Data Analysis
# ----------------------------

# Basic statistics
print("\nStatistical summary:")
print(df.describe())

# Grouping by species and computing mean
grouped = df.groupby("species").mean()
print("\nMean values grouped by species:")
print(grouped)

# Observations
print("\nObservations:")
print("-> Virginica tends to have the largest petal and sepal sizes.")
print("-> Setosa has the smallest values across most measurements.")

# ----------------------------
# Task 3: Data Visualization
# ----------------------------

# Set a style for seaborn
sns.set(style="whitegrid")

# 1. Line chart (trend over index as example, since Iris has no time column)
df[["sepal length (cm)", "petal length (cm)"]].plot(kind="line", title="Sepal & Petal Length Trends")
plt.xlabel("Index")
plt.ylabel("Length (cm)")
plt.show()

# 2. Bar chart (average petal length per species)
grouped["petal length (cm)"].plot(kind="bar", title="Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal length)
df["sepal length (cm)"].plot(kind="hist", bins=20, title="Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.show()

# 4. Scatter plot (sepal length vs petal length)
plt.scatter(df["sepal length (cm)"], df["petal length (cm)"], c=df["species"].map({"setosa": "red", "versicolor": "green", "virginica": "blue"}))
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(["Setosa", "Versicolor", "Virginica"])
plt.show()

# ----------------------------
# Extra: Error Handling Example
# ----------------------------
try:
    wrong_df = pd.read_csv("non_existent_file.csv")
except FileNotFoundError:
    print("\nError: File not found. Please check the file path.")
