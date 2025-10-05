# Data Analysis with Pandas and Matplotlib
# Analyzing the Iris Dataset

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

print("="*60)
print("TASK 1: LOAD AND EXPLORE THE DATASET")
print("="*60)

# Load the Iris dataset
try:
    # Load iris dataset
    iris_data = load_iris()
    
    # Create a DataFrame
    df = pd.DataFrame(
        data=iris_data.data,
        columns=iris_data.feature_names
    )
    
    # Add the target column (species)
    df['species'] = pd.Categorical.from_codes(
        iris_data.target,
        iris_data.target_names
    )
    
    print("\n✓ Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape} (rows, columns)")
    
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()

# Display the first few rows
print("\n1. First 5 rows of the dataset:")
print("-" * 60)
print(df.head())

# Explore the structure of the dataset
print("\n2. Dataset Information:")
print("-" * 60)
print(f"Number of rows: {len(df)}")
print(f"Number of columns: {len(df.columns)}")
print("\nData types:")
print(df.dtypes)

# Check for missing values
print("\n3. Missing Values Check:")
print("-" * 60)
missing_values = df.isnull().sum()
print(missing_values)

if missing_values.sum() == 0:
    print("\n✓ No missing values found in the dataset!")
else:
    print(f"\n⚠ Total missing values: {missing_values.sum()}")
    # Fill or drop missing values
    df = df.fillna(df.mean(numeric_only=True))
    print("✓ Missing values have been filled with column means.")

print("\n" + "="*60)
print("TASK 2: BASIC DATA ANALYSIS")
print("="*60)

# Compute basic statistics
print("\n1. Basic Statistics of Numerical Columns:")
print("-" * 60)
print(df.describe())

# Perform grouping and compute mean
print("\n2. Mean Values Grouped by Species:")
print("-" * 60)
species_means = df.groupby('species').mean()
print(species_means)

# Identify patterns and findings
print("\n3. Key Findings:")
print("-" * 60)
print("\nObservations:")
print("• Setosa has the smallest petal measurements but largest sepal width")
print("• Virginica has the largest measurements overall")
print("• Versicolor falls between Setosa and Virginica in most measurements")

# Additional analysis - correlation
print("\n4. Correlation Matrix:")
print("-" * 60)
correlation = df.select_dtypes(include=[np.number]).corr()
print(correlation)

print("\n" + "="*60)
print("TASK 3: DATA VISUALIZATION")
print("="*60)

# Create a figure with 4 subplots
fig = plt.figure(figsize=(16, 12))

# 1. Line Chart - Trends across samples
print("\n1. Creating Line Chart...")
ax1 = plt.subplot(2, 2, 1)
for species in df['species'].unique():
    species_data = df[df['species'] == species]
    plt.plot(
        species_data.index,
        species_data['sepal length (cm)'],
        label=species,
        marker='o',
        markersize=3,
        alpha=0.7
    )
plt.title('Sepal Length Trends Across Samples', fontsize=14, fontweight='bold')
plt.xlabel('Sample Index', fontsize=12)
plt.ylabel('Sepal Length (cm)', fontsize=12)
plt.legend(title='Species')
plt.grid(True, alpha=0.3)

# 2. Bar Chart - Average measurements by species
print("2. Creating Bar Chart...")
ax2 = plt.subplot(2, 2, 2)
species_means_subset = species_means[['sepal length (cm)', 'petal length (cm)']]
x = np.arange(len(species_means_subset.index))
width = 0.35

bars1 = plt.bar(x - width/2, species_means_subset['sepal length (cm)'], 
                width, label='Sepal Length', alpha=0.8, color='skyblue')
bars2 = plt.bar(x + width/2, species_means_subset['petal length (cm)'], 
                width, label='Petal Length', alpha=0.8, color='lightcoral')

plt.title('Average Length Measurements by Species', fontsize=14, fontweight='bold')
plt.xlabel('Species', fontsize=12)
plt.ylabel('Length (cm)', fontsize=12)
plt.xticks(x, species_means_subset.index)
plt.legend()
plt.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}', ha='center', va='bottom', fontsize=9)

# 3. Histogram - Distribution of petal width
print("3. Creating Histogram...")
ax3 = plt.subplot(2, 2, 3)
plt.hist(df['petal width (cm)'], bins=20, color='mediumseagreen', 
         alpha=0.7, edgecolor='black')
plt.title('Distribution of Petal Width', fontsize=14, fontweight='bold')
plt.xlabel('Petal Width (cm)', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.grid(True, alpha=0.3, axis='y')

# Add statistical annotations
mean_val = df['petal width (cm)'].mean()
median_val = df['petal width (cm)'].median()
plt.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.2f}')
plt.axvline(median_val, color='blue', linestyle='--', linewidth=2, label=f'Median: {median_val:.2f}')
plt.legend()

# 4. Scatter Plot - Relationship between two variables
print("4. Creating Scatter Plot...")
ax4 = plt.subplot(2, 2, 4)
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species in df['species'].unique():
    species_data = df[df['species'] == species]
    plt.scatter(
        species_data['sepal length (cm)'],
        species_data['petal length (cm)'],
        c=colors[species],
        label=species,
        alpha=0.6,
        s=100,
        edgecolors='black',
        linewidth=0.5
    )

plt.title('Sepal Length vs Petal Length', fontsize=14, fontweight='bold')
plt.xlabel('Sepal Length (cm)', fontsize=12)
plt.ylabel('Petal Length (cm)', fontsize=12)
plt.legend(title='Species')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('iris_analysis_plots.png', dpi=300, bbox_inches='tight')
print("\n✓ All plots created successfully!")
print("✓ Plots saved as 'iris_analysis_plots.png'")
plt.show()

# Additional visualization - Correlation Heatmap
print("\n5. Creating Correlation Heatmap...")
plt.figure(figsize=(10, 8))
sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Correlation Heatmap of Iris Features', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Correlation heatmap saved as 'correlation_heatmap.png'")
plt.show()

# Summary of Findings
print("\n" + "="*60)
print("SUMMARY OF FINDINGS")
print("="*60)
print("""
1. Dataset Overview:
   • 150 samples with 5 columns (4 numerical features + 1 categorical)
   • No missing values
   • Three species: Setosa, Versicolor, and Virginica

2. Statistical Insights:
   • Strong positive correlation between petal length and petal width (0.96)
   • Moderate correlation between sepal length and petal length (0.87)
   • Setosa is distinctly different from the other two species

3. Visual Patterns:
   • Line chart shows clear separation of species based on measurements
   • Bar chart reveals Virginica has the largest average measurements
   • Histogram shows bimodal distribution in petal width
   • Scatter plot demonstrates clear clustering by species

4. Recommendations:
   • Petal measurements are better discriminators than sepal measurements
   • The dataset is well-balanced and suitable for classification tasks
   • Linear models could effectively separate these species
""")

print("\n✓ Analysis completed successfully!")
print("="*60)