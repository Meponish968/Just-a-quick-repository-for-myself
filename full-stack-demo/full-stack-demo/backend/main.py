from fastapi import FastAPI,HTTPException
from fastapi.middleware.cors import CORSMiddleware
from model import SimpleModel
from pydantic import BaseModel, Field
from utils import logger


app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"], # URL of React application
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the model
model = SimpleModel()


class PredictionInput(BaseModel):
    # Field defines constraints for input validation
    square_footage: int = Field(..., gt=0, description="Square footage of the house")  # Must be greater than 0
    bedrooms: int = Field(..., ge=1, le=10, description="Number of bedrooms")  # Must be between 1 and 10 inclusive

@app.get("/")
async def root():
    return {"message": "Welcome to the House Price Prediction API"}

@app.get("/predict/{square_footage}/{bedrooms}")
async def predict_price(square_footage: int, bedrooms: int):
    price = model.predict(square_footage, bedrooms)[0]
    return {"predicted_price": round(price, 2)}

 # Define a POST endpoint for predicting house prices
@app.post("/predict")
async def predict_price(input: PredictionInput):
    try:
        # Predict the price using the model
        price = model.predict(input.square_footage, input.bedrooms)[0]
        logger.info(f"Prediction made: {price} for {input.square_footage} sq ft, {input.bedrooms} bedrooms")

        # Return the predicted price
        return {"predicted_price": round(price, 2)}

    except Exception as e:
        # Handle any unexpected errors during prediction and raise a 500 Internal Server Error
        logger.error(f"Error during prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

