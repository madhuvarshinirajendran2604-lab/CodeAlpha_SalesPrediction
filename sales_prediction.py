import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
import joblib

# Load dataset
df = pd.read_csv("advertising.csv")

# Features and Target
X = df[['TV', 'radio', 'newspaper']]
y = df['sales']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = LinearRegression()

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("R2 Score:", round(r2, 4))
print("Mean Absolute Error:", round(mae, 2))

# Save Model
joblib.dump(model, "sales_prediction_model.pkl")

print("\nModel saved successfully!")