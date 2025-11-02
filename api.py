import gradio as gr
import torch
import torch.nn as nn
import torch.nn.functional as F
import librosa
import numpy as np
import soundfile as sf
import tempfile       
from transformers import AutoFeatureExtractor, HubertModel
import os
import sys
import time
import uvicorn
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse

# --- 1. Setup Models, Mappings, and Constants ---
# (This part is identical to your Gradio app)
print("--- Initializing FastAPI Server (Layer 7) ---")
start_time = time.time()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
TARGET_SR = 16000
MAX_LENGTH_SAMPLES = 80000 
MODEL_SAVE_PATH = "accent_classifier_advanced.pth"
HUBERT_MODEL_NAME = "facebook/hubert-base-ls960"

id2label = {0: 'andhra_pradesh', 1: 'gujrat', 2: 'jharkhand', 3: 'karnataka', 4: 'kerala', 5: 'tamil'}
recommendations = {
    'kerala': "Appam, Puttu, or Avial",
    'tamil': "Dosa, Idli, or Sambar",
    'andhra_pradesh': "Hyderabadi Biryani, Pesarattu, or Gongura",
    'karnataka': "Bisi Bele Bath, Mysore Pak, or Akki Roti",
    'gujrat': "Dhokla, Thepla, or Khandvi",
    'jharkhand': "Litti Chokha, Dhuska, or Rugra"
}

# --- C. Define Advanced Model (BiLSTM + Attention) ---
NUM_LABELS = 6
class HubertClassifier(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=384, num_labels=NUM_LABELS):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim, hidden_size=hidden_dim,
            num_layers=2, bidirectional=True, batch_first=True, dropout=0.3
        )
        self.attention_weights = nn.Linear(hidden_dim * 2, 1)
        self.output_layer = nn.Linear(hidden_dim * 2, num_labels)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        lstm_out, (hidden, cell) = self.lstm(x)
        att_weights = self.attention_weights(lstm_out).transpose(1, 2)
        att_softmax = F.softmax(att_weights, dim=2)
        attended_vector = torch.bmm(att_softmax, lstm_out).squeeze(1)
        x = self.dropout(attended_vector)
        logits = self.output_layer(x)
        return logits

# --- D. Load All Models (One-time operation on startup) ---
print("Loading HuBERT model and processor...")
hubert_processor = AutoFeatureExtractor.from_pretrained(HUBERT_MODEL_NAME)
hubert_model = HubertModel.from_pretrained(HUBERT_MODEL_NAME).to(device)
hubert_model.config.output_hidden_states = True
hubert_model.eval()

print(f"Loading trained classifier from {MODEL_SAVE_PATH}...")
classifier_model = HubertClassifier().to(device)
classifier_model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
classifier_model.eval()

print(f"--- App initialized in {time.time() - start_time:.2f} seconds ---")
print(f"--- Running on device: {device} ---")

# --- 2. Initialize FastAPI App ---
app = FastAPI()

# --- 3. The Core Prediction Function (Modified for API) ---
def process_audio(audio_file_path):
    try:
        audio_array, sr = librosa.load(audio_file_path, sr=TARGET_SR, mono=True)
        trimmed_audio, index = librosa.effects.trim(audio_array, top_db=25, frame_length=512, hop_length=128)
        
        if len(trimmed_audio) < 4000:
            return {"error": "No speech detected. Please speak clearly."}
        
        audio_array = trimmed_audio
            
    except Exception as e:
        print(f"Error processing audio file: {e}")
        return {"error": f"Could not process audio: {str(e)}"}
    
    if len(audio_array) > MAX_LENGTH_SAMPLES:
        audio_array = audio_array[:MAX_LENGTH_SAMPLES]
    else:
        padding = MAX_LENGTH_SAMPLES - len(audio_array)
        audio_array = np.pad(audio_array, (0, padding), 'constant')
    
    with torch.no_grad():
        inputs = hubert_processor(
            audio_array, sampling_rate=TARGET_SR, return_tensors="pt",
            padding="max_length", max_length=MAX_LENGTH_SAMPLES, truncation=True
        ).to(device)
        
        outputs = hubert_model(**inputs)
        hidden_states = outputs.hidden_states
        full_sequence_features = hidden_states[7] 

    with torch.no_grad():
        logits = classifier_model(full_sequence_features.float())
        probabilities = torch.softmax(logits, dim=1)
        confidence = probabilities.max().item() * 100
        prediction_id = torch.argmax(logits, dim=1).item()
        
    predicted_label = id2label[prediction_id]
    food_recommendation = recommendations.get(predicted_label, "No special recommendation.")
    accent_name = predicted_label.replace('_', ' ').title()
    
    print(f"Prediction complete: {accent_name} (Confidence: {confidence:.2f}%)")
    
    # Return a dictionary (it will be auto-converted to JSON)
    return {
        "accent": accent_name,
        "confidence": round(confidence, 2),
        "recommendation": food_recommendation
    }

# --- 4. Define the API Endpoint ---
@app.post("/predict/")
async def predict_accent_api(file: UploadFile = File(...)):
    """
    This endpoint accepts an audio file and returns the accent prediction.
    """
    # Librosa needs a file path. We save the uploaded file to a temporary file.
    with tempfile.NamedTemporaryFile(delete=True, suffix=".wav") as temp_audio_file:
        with open(temp_audio_file.name, "wb") as f:
            f.write(await file.read())
        
        # Now, process the saved temporary file
        result = process_audio(temp_audio_file.name)
        
    if "error" in result:
        return JSONResponse(status_code=400, content=result)
        
    return JSONResponse(status_code=200, content=result)

# --- 5. Run the API (for local testing) ---
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)