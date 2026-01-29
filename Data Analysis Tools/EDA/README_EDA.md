# Exploratory Data Analysis (EDA) Tool

This tool performs comprehensive exploratory data analysis on cleaned CSV files to identify patterns, trends, and summary statistics.

## Features

1. **Summary Statistics Calculation**:
   - Mean, median, mode, and standard deviation for numerical columns
   - Unique value counts and frequency analysis for categorical columns
   - Skewness and kurtosis measurements

2. **Data Visualization**:
   - Distribution histograms for all numerical features
   - Boxplots to identify outliers and data spread
   - Scatter matrix to visualize relationships between numerical features
   - Correlation heatmap to show feature correlations

3. **Missing Data Analysis**:
   - Identification of columns with missing values
   - Percentage calculations of missing data

## How to Use

1. Make sure your cleaned CSV files are in the `cleaned/` directory
2. Run the script:
   ```
   python eda_analysis.py
   ```
3. Select the file you want to analyze from the list
4. View the printed statistics in the console
5. Examine the generated visualization files:
   - `distribution_plots.png`
   - `boxplots.png`
   - `scatter_matrix.png`
   - `correlation_heatmap.png`

## Requirements

- Python 3.x
- pandas
- numpy
- matplotlib
- seaborn
- scipy

## Output

The tool generates both textual output in the console and visual output as PNG files in the current directory. These visualizations help identify patterns, outliers, and relationships in your data.

## Interpretation Guide

- **Histograms**: Show the distribution of values in each numerical column
- **Boxplots**: Display the spread and outliers of numerical data
- **Scatter Matrix**: Reveal relationships between pairs of numerical variables
- **Correlation Heatmap**: Highlight strong correlations (values close to 1 or -1)

Correlation values:
- 0.7 to 1.0: Strong positive correlation
- -0.7 to -1.0: Strong negative correlation
- 0.3 to 0.7: Moderate positive correlation
- -0.3 to -0.7: Moderate negative correlation
- 0 to 0.3: Weak positive correlation
- 0 to -0.3: Weak negative correlation
