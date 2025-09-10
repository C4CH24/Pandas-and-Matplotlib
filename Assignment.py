import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import numpy as np

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Task 1: Load and Explore the Dataset
try:
    # Load Iris dataset
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = [iris.target_names[i] for i in iris.target]
    
    print("Dataset loaded successfully!")
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    
    print("\nDataset structure:")
    print(df.info())
    
    print("\nMissing values:")
    print(df.isnull().sum())
    
    # Clean data (though Iris dataset is already clean)
    df_clean = df.dropna()
    print(f"\nDataset cleaned. Original shape: {df.shape}, Cleaned shape: {df_clean.shape}")

except Exception as e:
    print(f"Error loading dataset: {e}")

# Task 2: Basic Data Analysis
print("\n" + "="*50)
print("BASIC DATA ANALYSIS")
print("="*50)

print("\nBasic statistics of numerical columns:")
print(df_clean.describe())

print("\nMean values by species:")
species_means = df_clean.groupby('species').mean()
print(species_means)

print("\nInteresting findings:")
print("- Setosa species has significantly smaller petal dimensions")
print("- Versicolor and Virginica have overlapping but distinct measurements")
print("- Sepal width shows least variation across species")

# Task 3: Data Visualization
print("\n" + "="*50)
print("DATA VISUALIZATION")
print("="*50)

# Create figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Iris Dataset Analysis', fontsize=16, fontweight='bold')

# 1. Line chart (simulated time trend - using index as pseudo-time)
axes[0, 0].plot(df_clean.index[:50], df_clean['sepal length (cm)'][:50], 
                marker='o', linewidth=2, label='Sepal Length')
axes[0, 0].plot(df_clean.index[:50], df_clean['petal length (cm)'][:50], 
                marker='s', linewidth=2, label='Petal Length')
axes[0, 0].set_title('Trend of Sepal and Petal Length (First 50 Samples)')
axes[0, 0].set_xlabel('Sample Index')
axes[0, 0].set_ylabel('Length (cm)')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Bar chart - Average measurements by species
species_means[['sepal length (cm)', 'sepal width (cm)', 
               'petal length (cm)', 'petal width (cm)']].plot(kind='bar', ax=axes[0, 1])
axes[0, 1].set_title('Average Measurements by Species')
axes[0, 1].set_xlabel('Species')
axes[0, 1].set_ylabel('Measurement (cm)')
axes[0, 1].tick_params(axis='x', rotation=45)
axes[0, 1].grid(True, alpha=0.3)

# 3. Histogram - Distribution of sepal length
axes[1, 0].hist(df_clean['sepal length (cm)'], bins=15, alpha=0.7, 
                color='skyblue', edgecolor='black')
axes[1, 0].set_title('Distribution of Sepal Length')
axes[1, 0].set_xlabel('Sepal Length (cm)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].grid(True, alpha=0.3)

# 4. Scatter plot - Sepal length vs Petal length colored by species
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species in df_clean['species'].unique():
    subset = df_clean[df_clean['species'] == species]
    axes[1, 1].scatter(subset['sepal length (cm)'], subset['petal length (cm)'], 
                      label=species, alpha=0.7, s=50)
axes[1, 1].set_title('Sepal Length vs Petal Length by Species')
axes[1, 1].set_xlabel('Sepal Length (cm)')
axes[1, 1].set_ylabel('Petal Length (cm)')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('iris_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Additional insights
print("\n" + "="*50)
print("ADDITIONAL INSIGHTS")
print("="*50)
print("1. Setosa species is clearly distinguishable with small petals")
print("2. Versicolor and Virginica show some overlap but can be separated")
print("3. Petal measurements are more discriminative than sepal measurements")
print("4. Virginica has the largest flowers on average")
print("5. Visualizations confirm the statistical findings")

# Save results to file
with open('analysis_summary.txt', 'w') as f:
    f.write("IRIS DATASET ANALYSIS SUMMARY\n")
    f.write("="*30 + "\n\n")
    f.write("Basic Statistics:\n")
    f.write(str(df_clean.describe()) + "\n\n")
    f.write("Species-wise Means:\n")
    f.write(str(species_means) + "\n\n")
    f.write("Key Findings:\n")
    f.write("- Setosa has distinct small petal measurements\n")
    f.write("- Petal dimensions are better discriminators than sepal\n")
    f.write("- Virginica shows the largest average measurements\n")

print("\nAnalysis complete! Results saved to 'analysis_summary.txt'")
print("Visualizations saved to 'iris_analysis.png'")