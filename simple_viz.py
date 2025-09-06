import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set up matplotlib to avoid Chinese font issues
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.unicode_minus'] = False

print("Starting visualization...")

# Load data
try:
    df = pd.read_csv('problem1_core_modeling_data.csv')
    print(f"Data loaded: {len(df)} samples")
    print(f"Columns: {list(df.columns)}")
except Exception as e:
    print(f"Error loading data: {e}")
    exit()

# Create a simple test visualization
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 1. Y chromosome concentration distribution
axes[0, 0].hist(df['Y染色体浓度（%）'], bins=30, color='skyblue', edgecolor='black', alpha=0.7)
axes[0, 0].set_title('Y Chromosome Concentration Distribution')
axes[0, 0].set_xlabel('Y Chromosome Concentration (%)')
axes[0, 0].set_ylabel('Frequency')

# 2. Gestational week distribution  
axes[0, 1].hist(df['检测孕周_连续'], bins=20, color='lightcoral', edgecolor='black', alpha=0.7)
axes[0, 1].set_title('Gestational Week Distribution')
axes[0, 1].set_xlabel('Gestational Week')
axes[0, 1].set_ylabel('Frequency')

# 3. Scatter plot: Y concentration vs Gestational week
axes[1, 0].scatter(df['检测孕周_连续'], df['Y染色体浓度（%）'], alpha=0.6, color='green')
corr = df['检测孕周_连续'].corr(df['Y染色体浓度（%）'])
axes[1, 0].set_title(f'Y Conc. vs Gestational Week (r={corr:.3f})')
axes[1, 0].set_xlabel('Gestational Week')
axes[1, 0].set_ylabel('Y Chromosome Concentration (%)')

# 4. Box plot by IVF method
natural = df[df['IVF妊娠方式'] == 0]['Y染色体浓度（%）']
ivf = df[df['IVF妊娠方式'] == 1]['Y染色体浓度（%）']
axes[1, 1].boxplot([natural, ivf], labels=['Natural', 'IVF'])
axes[1, 1].set_title('Y Concentration by Pregnancy Method')
axes[1, 1].set_ylabel('Y Chromosome Concentration (%)')

plt.tight_layout()
plt.savefig('simple_visualization.png', dpi=300, bbox_inches='tight')
print("Simple visualization saved as 'simple_visualization.png'")

# Show basic statistics
print("\nBasic Statistics:")
print(df[['检测孕周_连续', 'C', 'K', 'Y染色体浓度（%）']].describe())

plt.show()
