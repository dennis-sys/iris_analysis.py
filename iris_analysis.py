# =============================================================
# ASSIGNMENT: Analyzing Data with Pandas & Visualizing with Matplotlib
# DATASET: IRIS (via sklearn.datasets)
# AUTHOR: Your AI Friend 😊
# =============================================================

# ----------------------------
# 1. IMPORT LIBRARIES
# ----------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import sys

# Set plotting style
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# ----------------------------
# 2. LOAD AND EXPLORE DATASET
# ----------------------------
print("🔍 LOADING AND EXPLORING DATASET...")

try:
    # Load Iris dataset
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    
    print("\n✅ Dataset loaded successfully!")
    
except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    sys.exit(1)

# Display first few rows
print("\n📋 First 5 rows of the dataset:")
print(df.head())

# Display data types and structure
print("\n📊 Data types and info:")
print(df.info())

# Check for missing values
print("\n❓ Missing values per column:")
print(df.isnull().sum())

# Handle missing values (none expected in Iris, but good practice)
if df.isnull().sum().sum() > 0:
    print("🧹 Cleaning: Filling missing values with column mean...")
    for col in df.select_dtypes(include=['float64', 'int64']).columns:
        df[col].fillna(df[col].mean(), inplace=True)
else:
    print("✅ No missing values found. Dataset is clean!")

# ----------------------------
# 3. BASIC DATA ANALYSIS
# ----------------------------
print("\n📈 BASIC STATISTICS (.describe()):")
print(df.describe())

print("\n🧮 GROUPING BY SPECIES AND COMPUTING MEANS:")
grouped = df.groupby('species').mean()
print(grouped)

# Identify patterns
print("\n🔍 OBSERVATIONS & PATTERNS:")
print("- Iris virginica has the highest mean values for all features.")
print("- Iris setosa has the smallest petal dimensions, making it easily distinguishable.")
print("- Petal length shows the most significant variation across species — useful for classification.")

# ----------------------------
# 4. DATA VISUALIZATION
# ----------------------------
print("\n🎨 GENERATING PLOTS...")

# ---- PLOT 1: LINE CHART (simulated trend over species) ----
plt.figure(figsize=(10, 6))
features = df.columns[:-1]  # Exclude 'species'
for feature in features:
    plt.plot(grouped.index, grouped[feature], marker='o', label=feature)

plt.title('📈 Average Measurements by Species (Line Chart)', fontsize=16)
plt.xlabel('Species', fontsize=12)
plt.ylabel('Average Measurement (cm)', fontsize=12)
plt.legend(title='Features')
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# ---- PLOT 2: BAR CHART (Average Petal Length per Species) ----
plt.figure(figsize=(8, 6))
plt.bar(grouped.index, grouped['petal length (cm)'], color=['#FF6F61', '#6B5B95', '#88B04B'])
plt.title('📊 Average Petal Length by Species (Bar Chart)', fontsize=16)
plt.xlabel('Species', fontsize=12)
plt.ylabel('Average Petal Length (cm)', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# ---- PLOT 3: HISTOGRAM (Distribution of Sepal Length) ----
plt.figure(figsize=(8, 6))
plt.hist(df['sepal length (cm)'], bins=15, color='#FFA07A', edgecolor='black', alpha=0.7)
plt.title('📉 Distribution of Sepal Length (Histogram)', fontsize=16)
plt.xlabel('Sepal Length (cm)', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# ---- PLOT 4: SCATTER PLOT (Sepal Length vs Petal Length) ----
plt.figure(figsize=(8, 6))
species_colors = {'setosa': '#FF6F61', 'versicolor': '#6B5B95', 'virginica': '#88B04B'}
for species in df['species'].unique():
    subset = df[df['species'] == species]
    plt.scatter(subset['sepal length (cm)'], subset['petal length (cm)'], 
                label=species, alpha=0.7, s=60, color=species_colors[species])

plt.title('🔵 Sepal Length vs Petal Length by Species (Scatter Plot)', fontsize=16)
plt.xlabel('Sepal Length (cm)', fontsize=12)
plt.ylabel('Petal Length (cm)', fontsize=12)
plt.legend(title='Species')
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# ----------------------------
# 5. CONCLUSION
# ----------------------------
print("\n🎉 ANALYSIS COMPLETE!")
