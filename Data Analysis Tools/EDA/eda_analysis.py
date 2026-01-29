import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os
import glob

# Set style for better-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def calculate_summary_statistics(df):
    """
    Calculate comprehensive summary statistics for the dataset
    """
    print("=" * 50)
    print("SUMMARY STATISTICS")
    print("=" * 50)
    
    # Basic info
    print(f"Dataset Shape: {df.shape}")
    print(f"Number of Rows: {df.shape[0]}")
    print(f"Number of Columns: {df.shape[1]}")
    
    # Numerical columns summary
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    if len(numerical_cols) > 0:
        print(f"\nNumerical Columns: {list(numerical_cols)}")
        print("\nDetailed Statistics:")
        desc_stats = df[numerical_cols].describe()
        print(desc_stats)
        
        # Additional statistics
        print("\nAdditional Statistics:")
        for col in numerical_cols:
            print(f"\n{col}:")
            print(f"  Mean: {df[col].mean():.2f}")
            print(f"  Median: {df[col].median():.2f}")
            print(f"  Mode: {df[col].mode().iloc[0] if not df[col].mode().empty else 'N/A'}")
            print(f"  Standard Deviation: {df[col].std():.2f}")
            print(f"  Skewness: {df[col].skew():.2f}")
            print(f"  Kurtosis: {df[col].kurtosis():.2f}")
    else:
        print("\nNo numerical columns found in the dataset.")
    
    # Categorical columns summary
    categorical_cols = df.select_dtypes(include=['object']).columns
    if len(categorical_cols) > 0:
        print(f"\nCategorical Columns: {list(categorical_cols)}")
        for col in categorical_cols:
            print(f"\n{col}:")
            print(f"  Unique Values: {df[col].nunique()}")
            print(f"  Most Frequent: {df[col].mode().iloc[0] if not df[col].mode().empty else 'N/A'}")
            print(f"  Top 5 Values:")
            print(df[col].value_counts().head())
    
    return numerical_cols, categorical_cols

def plot_distributions(df, numerical_cols):
    """
    Plot distribution histograms for numerical columns
    """
    if len(numerical_cols) == 0:
        print("No numerical columns to plot.")
        return
    
    print("\nGenerating distribution plots...")
    
    # Determine grid size for subplots
    n_cols = min(3, len(numerical_cols))
    n_rows = (len(numerical_cols) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = [axes]
    elif n_rows == 1 or n_cols == 1:
        axes = axes.flatten()
    else:
        axes = axes.flatten()
    
    for i, col in enumerate(numerical_cols):
        if i < len(axes):
            ax = axes[i]
            df[col].hist(bins=30, ax=ax, color='skyblue', edgecolor='black', alpha=0.7)
            ax.set_title(f'Distribution of {col}')
            ax.set_xlabel(col)
            ax.set_ylabel('Frequency')
    
    # Hide empty subplots
    for i in range(len(numerical_cols), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig('distribution_plots.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Distribution plots saved as 'distribution_plots.png'")

def plot_boxplots(df, numerical_cols):
    """
    Plot boxplots for numerical columns
    """
    if len(numerical_cols) == 0:
        print("No numerical columns to plot.")
        return
    
    print("\nGenerating boxplots...")
    
    # Determine grid size for subplots
    n_cols = min(3, len(numerical_cols))
    n_rows = (len(numerical_cols) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = [axes]
    elif n_rows == 1 or n_cols == 1:
        axes = axes.flatten()
    else:
        axes = axes.flatten()
    
    for i, col in enumerate(numerical_cols):
        if i < len(axes):
            ax = axes[i]
            df.boxplot(column=col, ax=ax)
            ax.set_title(f'Boxplot of {col}')
            ax.set_ylabel(col)
    
    # Hide empty subplots
    for i in range(len(numerical_cols), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig('boxplots.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Boxplots saved as 'boxplots.png'")

def plot_scatter_matrix(df, numerical_cols, max_cols=6):
    """
    Plot scatter matrix for numerical columns
    """
    if len(numerical_cols) < 2:
        print("Need at least 2 numerical columns for scatter plots.")
        return
    
    print("\nGenerating scatter matrix...")
    
    # Limit the number of columns for readability
    cols_to_plot = numerical_cols[:max_cols] if len(numerical_cols) > max_cols else numerical_cols
    
    # Create scatter matrix
    fig, axes = plt.subplots(len(cols_to_plot), len(cols_to_plot), figsize=(4*len(cols_to_plot), 4*len(cols_to_plot)))
    
    for i, col1 in enumerate(cols_to_plot):
        for j, col2 in enumerate(cols_to_plot):
            ax = axes[i, j]
            if i == j:
                # Diagonal - histogram
                ax.hist(df[col1].dropna(), bins=20, color='skyblue', edgecolor='black', alpha=0.7)
                ax.set_title(f'{col1}')
            elif i > j:
                # Lower triangle - scatter plot
                ax.scatter(df[col2], df[col1], alpha=0.6, color='coral')
                ax.set_xlabel(col2)
                ax.set_ylabel(col1)
                # Add correlation coefficient
                corr = df[[col1, col2]].corr().iloc[0, 1]
                ax.text(0.05, 0.95, f'r={corr:.2f}', transform=ax.transAxes, 
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            else:
                # Upper triangle - correlation heatmap value
                corr = df[[col1, col2]].corr().iloc[0, 1]
                ax.text(0.5, 0.5, f'r={corr:.2f}', transform=ax.transAxes, 
                        horizontalalignment='center', verticalalignment='center',
                        fontsize=14, fontweight='bold')
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_xticks([])
                ax.set_yticks([])
            
            # Remove tick labels for cleaner look
            if i != len(cols_to_plot) - 1:
                ax.set_xticklabels([])
            if j != 0:
                ax.set_yticklabels([])
    
    plt.tight_layout()
    plt.savefig('scatter_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Scatter matrix saved as 'scatter_matrix.png'")

def plot_correlation_heatmap(df, numerical_cols):
    """
    Plot correlation heatmap for numerical columns
    """
    if len(numerical_cols) < 2:
        print("Need at least 2 numerical columns for correlation analysis.")
        return
    
    print("\nGenerating correlation heatmap...")
    
    # Calculate correlation matrix
    corr_matrix = df[numerical_cols].corr()
    
    # Create heatmap
    plt.figure(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))  # Mask for upper triangle
    heatmap = sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                          square=True, linewidths=0.5, cbar_kws={"shrink": .8})
    plt.title('Correlation Matrix Heatmap', fontsize=16, pad=20)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Correlation heatmap saved as 'correlation_heatmap.png'")
    
    # Print strong correlations
    print("\nStrong Correlations (|r| > 0.7):")
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) > 0.7:
                print(f"  {corr_matrix.columns[i]} - {corr_matrix.columns[j]}: {corr_val:.2f}")

def analyze_missing_data(df):
    """
    Analyze missing data in the dataset
    """
    print("\n" + "=" * 50)
    print("MISSING DATA ANALYSIS")
    print("=" * 50)
    
    missing_data = df.isnull().sum()
    missing_percent = 100 * missing_data / len(df)
    
    missing_df = pd.DataFrame({
        'Missing Count': missing_data,
        'Percentage': missing_percent
    })
    
    missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
    
    if len(missing_df) > 0:
        print("Columns with missing values:")
        print(missing_df)
    else:
        print("No missing values found in the dataset.")

def list_cleaned_files():
    """
    List all cleaned CSV files in the cleaned directory
    """
    cleaned_files = glob.glob("cleaned/*.csv")
    return cleaned_files

def select_file_interactive():
    """
    Interactive file selection
    """
    cleaned_files = list_cleaned_files()
    
    if not cleaned_files:
        print("No cleaned CSV files found in the cleaned directory.")
        return None
    
    print("\nAvailable cleaned CSV files:")
    for i, file in enumerate(cleaned_files, 1):
        print(f"{i}. {os.path.basename(file)}")
    
    try:
        choice = int(input(f"\nEnter the number of the file you want to analyze (1-{len(cleaned_files)}): "))
        if 1 <= choice <= len(cleaned_files):
            return cleaned_files[choice-1]
        else:
            print("Invalid choice.")
            return None
    except ValueError:
        print("Invalid input. Please enter a number.")
        return None

def perform_eda(file_path):
    """
    Perform comprehensive EDA on the selected dataset
    """
    try:
        # Read the CSV file
        print(f"Reading file: {file_path}")
        df = pd.read_csv(file_path)
        print(f"Dataset loaded successfully with shape: {df.shape}")
        
        # Analyze missing data
        analyze_missing_data(df)
        
        # Calculate summary statistics
        numerical_cols, categorical_cols = calculate_summary_statistics(df)
        
        # Generate visualizations
        plot_distributions(df, numerical_cols)
        plot_boxplots(df, numerical_cols)
        plot_scatter_matrix(df, numerical_cols)
        plot_correlation_heatmap(df, numerical_cols)
        
        print("\n" + "=" * 50)
        print("EDA COMPLETE")
        print("=" * 50)
        print("All visualizations have been saved as PNG files in the current directory.")
        print("Summary statistics and correlation information printed above.")
        
        return df
        
    except Exception as e:
        print(f"Error performing EDA on file {file_path}: {e}")
        return None

def main():
    """
    Main interactive function
    """
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS (EDA) TOOL")
    print("=" * 60)
    print("This tool will analyze your cleaned CSV files and generate:")
    print("- Summary statistics (mean, median, mode, std deviation)")
    print("- Distribution histograms")
    print("- Boxplots")
    print("- Scatter plots")
    print("- Correlation analysis")
    print()
    
    # Get file to analyze
    file_path = select_file_interactive()
    
    if file_path is None:
        return
    
    # Perform EDA
    print(f"\nPerforming EDA on: {os.path.basename(file_path)}")
    df = perform_eda(file_path)
    
    if df is not None:
        print("\nEDA completed successfully!")
        print("Check the generated PNG files for visualizations.")

if __name__ == "__main__":
    main()
