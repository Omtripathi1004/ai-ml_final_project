import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error,precision_score
from sklearn.model_selection import train_test_split
df = pd.read_csv("crop_yield.csv", low_memory= True)

# Clean whitespace from text columns
for col in ["Crop", "Season", "State"]:
    df[col] = df[col].astype(str).str.strip()

# Clean Yield column (remove text artifacts and convert to float)
df['Yield'] = pd.to_numeric(df['Yield'].astype(str).str.replace(r'[a-zA-Z]+', '', regex=True), errors='coerce')

print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())
print(df.duplicated())

X = df.drop(columns=["Yield", "Production"])
y = df["Yield"]

# EDA(Explortory Data Analysis)

# 1. Crop-wise Average rainfall 

crop_rain = df.groupby("Crop")["Annual_Rainfall"].mean().reset_index()
plt.figure(figsize = (12,8))
plt.bar(crop_rain["Crop"], crop_rain["Annual_Rainfall"], color = "gold")
plt.xlabel("Crop Name")
plt.ylabel("Average Rainfall")
plt.title("Crop-wise average rainfall")
plt.xticks(rotation=90)
plt.tight_layout()  
plt.show()

# 2. Yield Distribution

plt.figure(figsize= (8,6))
plt.scatter(df["Yield"], df["Crop_Year"], color="red", alpha=0.5, s=15)
plt.xlabel("Yield")
plt.ylabel("Year")
plt.grid()
plt.title("Yield Distribution")
plt.tight_layout()    
plt.show()

# 3. Rainfall vs Yield 

plt.figure(figsize= (8,6))
plt.scatter(df["Annual_Rainfall"], df["Yield"], alpha=0.5, s=15)
plt.xlabel("Average rainfall")
plt.ylabel("Yield")
plt.grid()
plt.title("Rainfall vs Yield")
plt.tight_layout()
plt.show()

# 4. State-wise average yield

state_avg= df.groupby("State" , as_index=False)["Yield"].mean()
print(state_avg)
plt.figure(figsize= (12,10))
plt.barh(state_avg["State"], state_avg["Yield"], color="pink")
plt.xlabel("Average Yield")
plt.ylabel("State")
plt.title("State-wise average yield")
plt.tight_layout()
plt.show()

# feature Scaling

X = pd.get_dummies(X,columns = ["Crop","State","Season"])
print(X)
train_columns = X.columns


X_train,X_test,y_train,y_test = train_test_split(X,y,test_size= 0.20,random_state=564)

model = RandomForestRegressor(n_estimators=100, max_depth=22, random_state=564)
model.fit(X_train,y_train)

y_pred = model.predict(X_test)

r2 = r2_score(y_test,y_pred)
mae = mean_absolute_error(y_test,y_pred)
mse = mean_squared_error(y_test,y_pred)
accuracy = np.mean(np.abs(y_test - y_pred) <= 2.0) * 100

print(f'Mean Absolute Error: {round(mae, 2)}')
print(f'Mean Squared Error: {round(mse, 2)}')
print(f'R-squared: {round(r2, 4)}')
print(f'Accuracy Score: {round(accuracy, 2)}%')


# Actual Vs Predicted graph

plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, color='blue', alpha=0.7)
plt.xlabel('Actual Yield')
plt.ylabel('Predicted Yield')
plt.title('Actual vs Predicted Yield')
plt.grid(True)
plt.tight_layout()
plt.show()

# user input part

crop = input("Enter Crop Name: ").strip()
year = int(input("Enter Crop Year: "))
season = input("Enter Season: ").strip()
state = input("Enter State: ").strip()
area = float(input("Enter Area: "))
rainfall = float(input("Enter Average Rainfall: "))
fertilizer = float(input("Enter Fertilizer Used: "))
pesticide = float(input("Enter Pesticide Used: "))

# input validation
valid_crops = df["Crop"].unique()
valid_seasons = df["Season"].unique()
valid_states = df["State"].unique()

if crop not in valid_crops:
    print(f"Error: '{crop}' is not a valid Crop present in the dataset.")
elif season not in valid_seasons:
    print(f"Error: '{season}' is not a valid Season present in the dataset.")
elif state not in valid_states:
    print(f"Error: '{state}' is not a valid State present in the dataset.")
else:
    # creating a new dataframe
    
    newdf = pd.DataFrame({
        "Crop_Year": [year],
        "Crop": [crop],
        "Season": [season],
        "State": [state],
        "Area": [area],
        "Annual_Rainfall": [rainfall],
        "Fertilizer": [fertilizer],
        "Pesticide": [pesticide]
    })
    
    newdf = pd.get_dummies(newdf)
    
    newdf =  newdf.reindex(columns = train_columns,fill_value=0)
    
    prediction = model.predict(newdf)
    print(f"Prediction Crop Yield: {prediction[0]:.2f} tons")


