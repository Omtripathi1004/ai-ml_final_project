# Crop Yield Prediction Project

# Objective of the Project:
The main objective of this project is to build a machine learning model that can accurately predict crop yields based on factors like rainfall, location, and the amount of fertilizer or pesticide used.

# Key Insights:
- Rainfall and fertilizer use play a significant role in determining the final crop yield.
- The Random Forest model provides highly accurate predictions (around 91%), handling the complex patterns in agricultural data much better than simple linear models.

This internship project processes crop yield data, performs Exploratory Data Analysis (EDA), corrects data visualization flaws, trains a Machine Learning model, and evaluates yield predictions.

# Files in Workspace:

- crop_yield.py: Python script that trains and tests the Random Forest model for crop yield prediction.
- crop_yield.csv: The dataset containing 19,689 entries of crop data.

# Random Forest Regression Metrics:

- Model Used: Random Forest Regression
- R2 Score: 0.9884
- Accuracy Score: 91.32%
- Mean Absolute Error (MAE): 7.56
- Mean Squared Error (MSE): 9555.99

# How to Run the Code:

1. Open your terminal or command prompt.
2. Run the following command:
python crop_yield.py
3. Enter the crop details when prompted to get a prediction. You can use the examples in test_data.txt for this.
