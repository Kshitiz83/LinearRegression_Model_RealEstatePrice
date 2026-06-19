from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# 1. Initialize the FastAPI application
app = FastAPI(title="House Price Prediction API")

# 2. Load your saved machine learning model
model = joblib.load("linear_regression_model.pkl")

# 3. Define what data the API expects to receive (The Menu)
# To keep it simple, we will pass 3 top features from your analysis
class HouseFeatures(BaseModel):
    GrLivArea: float          # Living area square feet (numeric)
    MSZoning_FV: int          # Is it in Floating Village zone? (1 for Yes, 0 for No)
    Condition2_RRAe: int      # Is it next to the railroad? (1 for Yes, 0 for No)

# 4. Create the prediction endpoint (The Waiter)
@app.post("/predict")
def predict_price(data: HouseFeatures):
    # Setup a full-sized array of zeros matching your exact training feature count
    # (Since your model trained on over 200 encoded features, we need the exact same structure)
    num_features = model.n_features_in_
    input_array = np.zeros((1, num_features))
    
    # Map our sample inputs back into the array (using dummy baseline positions for simplicity)
    input_array[0, 0] = data.GrLivArea
    input_array[0, 1] = data.MSZoning_FV
    input_array[0, 2] = data.Condition2_RRAe
    
    # Make the prediction (Remember: it outputs a logged value!)
    log_prediction = model.predict(input_array)
    
    # Convert it back to actual dollar amounts using exponential
    actual_price = np.expm1(log_prediction)[0]
    
    return {"predicted_sale_price": f"${actual_price:,.2f}"}
