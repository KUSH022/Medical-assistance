import pickle
import json
import numpy as np
import os
import warnings

# Suppress sklearn warnings about feature names (since we pass numpy arrays)
warnings.filterwarnings("ignore", category=UserWarning)

# Define paths relative to the project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "model", "encoder.pkl")
SYMPTOMS_PATH = os.path.join(BASE_DIR, "model", "symptoms_list.json")

# Global variables to cache loaded artifacts
_model = None
_encoder = None
_symptoms_list = None

def load_artifacts():
    """Load ML artifacts into memory if not already loaded."""
    global _model, _encoder, _symptoms_list
    
    if _model is None:
        try:
            with open(MODEL_PATH, "rb") as f:
                _model = pickle.load(f)
            with open(ENCODER_PATH, "rb") as f:
                _encoder = pickle.load(f)
            with open(SYMPTOMS_PATH, "r") as f:
                _symptoms_list = json.load(f)
        except FileNotFoundError as e:
            print(f"Error loading artifacts: {e}")
            print("Please ensure you have run the Jupyter Notebook to generate the model files.")
            return False
    return True

def convert_symptoms_to_vector(user_symptoms: list) -> np.ndarray:
    """
    Convert a list of string symptoms into a binary vector (1s and 0s) 
    matching the training dataset's exact feature columns.
    """
    if not load_artifacts():
        return np.zeros((1, 132))  # fallback safe vector
    
    # Normalize user symptoms to match dataset format (lowercase, underscores)
    normalized_input = [s.strip().lower().replace(" ", "_") for s in user_symptoms]
    
    # Create the binary vector
    vector = [1 if symptom in normalized_input else 0 for symptom in _symptoms_list]
    
    return np.array(vector).reshape(1, -1)

def predict_disease(input_vector: np.ndarray) -> dict:
    """
    Given a prepared input binary vector, predict the disease and return 
    the top prediction along with its confidence score (if applicable).
    """
    if not load_artifacts():
        return {"disease": "Unknown", "confidence": 0.0, "error": "Model not loaded"}
    
    try:
        # Predict the class index
        predicted_class_idx = _model.predict(input_vector)[0]
        predicted_disease = _encoder.inverse_transform([predicted_class_idx])[0]
        
        # Try to get confidence score
        confidence = None
        if hasattr(_model, "predict_proba"):
            proba = _model.predict_proba(input_vector)[0]
            confidence = round(float(proba[predicted_class_idx]) * 100, 2)
            
        return {
            "disease": predicted_disease,
            "confidence": confidence,
            "success": True
        }
    except Exception as e:
        return {
            "disease": "Error",
            "confidence": 0.0,
            "success": False,
            "error": str(e)
        }

# Pre-load artifacts when module is imported
load_artifacts()
