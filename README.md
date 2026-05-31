# Sales Prediction using Python

## Project Overview

This project predicts product sales based on advertising expenditure across different media platforms such as TV, Radio, and Newspaper.

## Objective

The objective of this project is to analyze the relationship between advertising budgets and sales, and build a machine learning model that can predict future sales.

## Dataset

The dataset contains:

* TV Advertising Budget
* Radio Advertising Budget
* Newspaper Advertising Budget
* Sales

## Technologies Used

* Python
* Pandas
* Scikit-learn
* Joblib

## Machine Learning Algorithm

* Linear Regression

## Project Workflow

1. Load the advertising dataset.
2. Select advertising features (TV, Radio, Newspaper).
3. Split data into training and testing sets.
4. Train a Linear Regression model.
5. Predict sales values.
6. Evaluate model performance.
7. Save the trained model.

## Results

* R² Score: 0.8994
* Mean Absolute Error (MAE): 1.46

## Files Included

* sales_prediction.py
* sales_prediction_model.pkl
* advertising.csv

## Conclusion

The Linear Regression model successfully predicted sales based on advertising expenditures. The model achieved an R² score of 0.8994, indicating strong predictive performance and demonstrating the impact of advertising on sales outcomes.
