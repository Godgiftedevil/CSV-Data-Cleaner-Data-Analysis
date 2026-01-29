# Regression Analysis Script

This Python script performs a simple linear regression analysis to predict the median value of owner-occupied homes (`MEDV`) based on the average number of rooms per dwelling (`RM`) using the Boston housing dataset.

## Features

- Loads the cleaned house prediction dataset
- Splits the data into training and testing sets
- Fits a linear regression model using scikit-learn
- Prints the model coefficients (slope and intercept)
- Evaluates the model using Mean Squared Error (MSE) and R-squared metrics

## Requirements

- Python 3.x
- pandas
- scikit-learn

## Usage

1. Ensure the dataset file `cleaned/4) house Prediction Data Set_cleaned.csv` is present in the `cleaned` directory.
2. Run the script:

```bash
python regression_analysis.py
```

3. The script will output the regression coefficient, intercept, mean squared error, and R-squared value.

## Notes

- The script assumes the dataset has no header and uses predefined column names based on the Boston housing dataset.
- The predictor variable is `RM` (average number of rooms per dwelling).
- The target variable is `MEDV` (median value of owner-occupied homes in $1000's).
