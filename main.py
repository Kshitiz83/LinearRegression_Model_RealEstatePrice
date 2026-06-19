from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Initialize application
app = FastAPI(title="House Price Prediction API")

# Load your saved machine learning model
model = joblib.load("linear_regression_model.pkl")

# Add a default home route so the main page works!
@app.get("/")
def home():
    return {"message": "API is running! Go to /docs to test predictions."}

# Define data structure
class HouseFeatures(BaseModel):
    GrLivArea: float          
    MSZoning_FV: int          
    Condition2_RRAe: int      

# Prediction endpoint
@app.post("/predict")
def predict_price(data: HouseFeatures):
    # Dynamically find how many features your model needs
    num_features = getattr(model, "n_features_in_", 243) # fallback number if needed
    input_array = np.zeros((1, num_features))
    
    # Safely assign your values to the first 3 feature columns
    input_array[0, 0] = data.GrLivArea
    input_array[0, 1] = data.MSZoning_FV
    input_array[0, 2] = data.Condition2_RRAe
    
    # Predict and reverse the log transformation
    log_prediction = model.predict(input_array)
    actual_price = np.expm1(log_prediction[0])
    
    return {"predicted_sale_price": f"${actual_price:,.2f}"}

