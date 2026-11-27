"""
SPAMGUAR AI- FASTAPI Back-End Server
COS30049 Assignment 3 Full-Stack Integration
Author: Jong Won Lee 
"""


# 1.cd backend
# 2. python -m py_compile main.py
# 3. python -m uvicorn main:app --reload --port 8000
# 4. http://127.0.0.1:8000/docs

from pathlib import Path
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
# Import feature extraction logic from preprocessor
from app.preprocessor import extract_spam_features


# --- Pathlib logics adopted from assignment 2 to set absolute path--- #
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "spam_classifier.joblib"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.joblib"


# --- Start(initialize) FastAPI application--- #
app = FastAPI(
    title="SPAMGUARD API",
    description = "Backend API Server for AI Spam & Phishing threat detection",
    version ="1.0.0"
)



# ---From Weeek 11 part A workshop--- #
# ---Setting up connection rule between React frontend(http://localhost:3000) and our backend--- #
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"], # React only interacts on port 3000 to the backend
    allow_credentials= True, # Accept credentials(login infos in a form of cookies)
    allow_methods=["*"], # Allow requests methods(GET,POST,PUT,DELETE)
    allow_headers=["*"] # Allows other extra request informations(idk).

)



"""
Load ML model and TF-IDF vectorizer at server start up

"""
classifier = None
vectorizer = None

@app.on_event("startup")
def load_ai_models():
    global classifier, vectorizer
    try:
        if MODEL_PATH.exists() and VECTORIZER_PATH.exists():
            classifier = joblib.load(MODEL_PATH)
            vectorizer = joblib.load(VECTORIZER_PATH)
            print("Successfully loaded spam_classifier.joblib and tfidf_vectorizer.joblib")

        else:
            classifier = None
            vectorizer = None
            print(f"[WARNING] Model file missing {MODEL_PATH.parent}.")

    except Exception as e:
        classifier = None
        vectorizer = None
        print(f"[ERROR] Failed to load joblib {e}")


# ---Pydantic model for input data validation (workshop 10 & 11)--- #

class PredictionInput(BaseModel):
    text: str = Field(..., 
                      description= "Raw text Message or email string to analyze")

# ---API Route part 1. A handful backend health check--- #



@app.get("/")
def home():
    return{"message":"SPAMGUARD FastAPI backend server is active.", 
           "Status":"Online"}


# ---API Route part 2. Spam prediction--- #
@app.post("/predict")
def predict_spam(payload: PredictionInput):
    
    raw_text= payload.text.strip()

    if not raw_text:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, 
                            detail= "Input text cannot be empty")
    if classifier is None or vectorizer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail= "AI model files are unavailable. Please check backend/models/."
        )
    try:
        # ---Step 1. Extract features using assignment 2 preprocessor--- #
        features = extract_spam_features(raw_text)

        clean_text = features["clean_body"]
        num_links = features["num_links"]
        has_susp = features["has_susp"]

        # ---Step 2. Vectorize cleanred text--- #

        text_vector = vectorizer.transform([clean_text])

        # ---Step 3. Predict message classification--- #

        prediction = classifier.predict(text_vector)
        prediction_label = int(prediction[0])


        # ---Step 4. Predict Spam probability--- #


        probabilities = classifier.predict_proba(text_vector)

        spam_index = list(classifier.classes_).index(1)
        spam_probability = float(probabilities[0][spam_index])
        legitimate_probability = float(1.0 - spam_probability)

        if spam_probability >= 0.75:
            threat_level = "High Risk"
        elif spam_probability >= 0.40:
            threat_level= "Medium Risk"

        else:
            threat_level ="Low Risk"


        return {
            "is_spam":prediction_label == 1,
            "label": "Likely Spam/ Phishing" if prediction_label == 1 else "legitimate Email (Ham)",
            "probability":round(spam_probability, 4),
            "legitimate_probability": round(legitimate_probability,4),
            "threat_level": threat_level,

            "features":{
                "num_links": num_links,
                "has_suspicious_words": has_susp,
                "clean_text": clean_text
            },
        }


            

    except HTTPException:
        raise

    except Exception as e:
        import traceback
        print(f"[ERROR] Prediction failed:{e}")
        traceback.print_exc()

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail= "An error occured during message analysis"
        )

        




        