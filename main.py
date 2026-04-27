from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from retargeting import process_npy_file
from faster_whisper import WhisperModel
import pandas as pd
import numpy as np
import os
import json
import torch
import torch.nn as nn
import tempfile

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Chemins dataset original ─────────────────────────────
DATASET_PATH  = r"C:\Users\dell\Downloads\MSL-DataSet\MSL-DataSet"
METADATA_PATH = r"C:\Users\dell\Downloads\MSL-DataSet\MSL-DataSet\metadata.csv"

df = pd.read_csv(METADATA_PATH)
df['text'] = df['text'].astype(str).str.strip()
print(f"✅ Dataset chargé: {len(df)} signes")

# ─── Modèle LSTM ──────────────────────────────────────────
class SignLSTM(nn.Module):
    def __init__(self, num_classes, embed_dim=128, hidden_dim=512,
                 num_layers=2, output_dim=225, seq_len=60, dropout=0.3):
        super().__init__()
        self.seq_len    = seq_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.embedding  = nn.Embedding(num_classes, embed_dim)
        self.h0_proj    = nn.Linear(embed_dim, num_layers * hidden_dim)
        self.c0_proj    = nn.Linear(embed_dim, num_layers * hidden_dim)
        self.lstm       = nn.LSTM(output_dim, hidden_dim, num_layers,
                                  batch_first=True,
                                  dropout=dropout if num_layers > 1 else 0)
        self.dropout    = nn.Dropout(dropout)
        self.fc_out     = nn.Linear(hidden_dim, output_dim)
        self.sigmoid    = nn.Sigmoid()

    def forward(self, labels, target_seq=None, teacher_forcing_ratio=0.0):
        B   = labels.size(0)
        emb = self.embedding(labels)
        h0  = self.h0_proj(emb).view(B, self.num_layers, self.hidden_dim).permute(1,0,2).contiguous()
        c0  = self.c0_proj(emb).view(B, self.num_layers, self.hidden_dim).permute(1,0,2).contiguous()
        outputs = []
        dec_in  = torch.zeros(B, 1, 225).to(labels.device)
        h, c    = h0, c0
        for t in range(self.seq_len):
            out, (h, c) = self.lstm(dec_in, (h, c))
            pred = self.sigmoid(self.fc_out(self.dropout(out)))
            outputs.append(pred)
            dec_in = pred
        return torch.cat(outputs, dim=1)


# ─── Charger LSTM ─────────────────────────────────────────
DEVICE       = torch.device("cpu")
MODEL_PATH   = r"C:\handtalk-backend\best_model.pth"
MAPPING_PATH = r"C:\handtalk-backend\label_mapping.json"
lstm_model   = None
word_to_id   = {}
NUM_CLASSES  = 0

if os.path.exists(MODEL_PATH) and os.path.exists(MAPPING_PATH):
    with open(MAPPING_PATH, encoding="utf-8") as f:
        label_mapping = json.load(f)
    word_to_id  = label_mapping["word_to_id"]
    NUM_CLASSES = label_mapping["num_classes"]
    lstm_model  = SignLSTM(num_classes=NUM_CLASSES, embed_dim=128, hidden_dim=512,
                           num_layers=2, output_dim=225, seq_len=60).to(DEVICE)
    checkpoint  = torch.load(MODEL_PATH, map_location=DEVICE)
    lstm_model.load_state_dict(checkpoint["model_state_dict"])
    lstm_model.eval()
    print(f"✅ Modèle LSTM chargé ({NUM_CLASSES} signes)")
else:
    print("⚠️  Modèle LSTM non trouvé")

# ─── Charger Whisper ──────────────────────────────────────
print("⏳ Chargement Whisper...")
whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
print("✅ Whisper chargé")


# ─── Helpers ──────────────────────────────────────────────
def find_sign(text):
    text = text.strip()
    match = df[df['text'] == text]
    if not match.empty:
        return match.iloc[0]
    for _, row in df.iterrows():
        if isinstance(row['text'], str) and (text in row['text'] or row['text'] in text):
            return row
    return None


def get_dataset_frames(text):
    row = find_sign(text)
    if row is None:
        return None, None
    kp_path = os.path.join(DATASET_PATH, "keypoints", f"{row['video_ID']}.npy")
    if not os.path.exists(kp_path):
        return None, None
    try:
        frames = process_npy_file(kp_path)
        return frames, row
    except Exception as e:
        print(f"❌ Erreur process_npy_file: {e}")
        return None, None


def predict_with_lstm(word: str):
    if lstm_model is None or word not in word_to_id:
        return None
    label_id = word_to_id[word]
    with torch.no_grad():
        kp = lstm_model(torch.LongTensor([label_id]).to(DEVICE))
    kp_3d = kp[0].cpu().numpy().reshape(60, 75, 3)
    return [frame.tolist() for frame in kp_3d]


# ─── Routes ───────────────────────────────────────────────

@app.get("/debug/{word}")
async def debug_npy(word: str):
    """Debug : voir le vrai format des fichiers .npy"""
    row = find_sign(word)
    if row is None:
        return {"error": f"Mot '{word}' non trouvé dans le dataset"}

    kp_path = os.path.join(DATASET_PATH, "keypoints", f"{row['video_ID']}.npy")
    if not os.path.exists(kp_path):
        return {"error": f"Fichier non trouvé: {kp_path}"}

    data = np.load(kp_path, allow_pickle=True)

    # Analyser le format
    result = {
        "word": word,
        "video_id": row['video_ID'],
        "file_path": kp_path,
        "shape": list(data.shape),
        "dtype": str(data.dtype),
        "ndim": int(data.ndim),
        "num_frames": int(data.shape[0]) if data.ndim >= 1 else 0,
    }

    # Valeurs min/max pour voir si c'est non-nul
    try:
        result["min_val"] = float(data.min())
        result["max_val"] = float(data.max())
        result["has_nonzero"] = bool(data.any())
    except:
        pass

    # Aperçu de la première frame
    if data.ndim == 1:
        result["format"] = "1D - format inconnu"
        result["frame0_raw"] = data[0].tolist() if hasattr(data[0], 'tolist') else str(data[0])
    elif data.ndim == 2:
        result["format"] = f"2D - ({data.shape[0]} frames x {data.shape[1]} valeurs)"
        result["frame0_sample"] = data[0][:15].tolist()  # 15 premières valeurs
    elif data.ndim == 3:
        result["format"] = f"3D - ({data.shape[0]} frames x {data.shape[1]} keypoints x {data.shape[2]} coords)"
        result["frame0_kp0"] = data[0][0].tolist()   # premier keypoint première frame
        result["frame0_kp11"] = data[0][11].tolist() if data.shape[1] > 11 else None  # épaule gauche

    return result


@app.post("/text-to-sign")
async def text_to_sign(body: dict):
    text = body.get("text", "").strip()
    if not text:
        return {"success": False, "error": "Texte vide"}

    # PRIORITÉ 1 : Dataset original
    frames, row = get_dataset_frames(text)
    if frames is not None:
        return {
            "success": True,
            "text": row['text'],
            "video_id": row['video_ID'],
            "source": "dataset",
            "frames": frames,
            "num_frames": len(frames)
        }

    # PRIORITÉ 2 : LSTM fallback
    lstm_frames = predict_with_lstm(text)
    if lstm_frames is not None:
        return {
            "success": True,
            "text": text,
            "source": "lstm",
            "frames": lstm_frames,
            "num_frames": len(lstm_frames)
        }

    return {"success": False, "error": f"Signe '{text}' non trouvé"}


@app.post("/predict-lstm")
async def predict_lstm_only(body: dict):
    text = body.get("text", "").strip()
    if not text:
        return {"success": False, "error": "Texte vide"}
    if lstm_model is None:
        return {"success": False, "error": "Modèle LSTM non chargé"}
    frames = predict_with_lstm(text)
    if frames is None:
        return {"success": False, "error": f"Mot '{text}' non reconnu"}
    return {"success": True, "text": text, "frames": frames, "num_frames": len(frames)}


@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(await audio.read())
            tmp_path = tmp.name
        segments, info = whisper_model.transcribe(tmp_path, language="ar", beam_size=5, vad_filter=True)
        text = " ".join([s.text for s in segments]).strip()
        os.unlink(tmp_path)
        return {"success": True, "text": text, "language": info.language, "duration": info.duration}
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.post("/voice-to-sign")
async def voice_to_sign(audio: UploadFile = File(...)):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(await audio.read())
            tmp_path = tmp.name
        segments, info = whisper_model.transcribe(tmp_path, language="ar", beam_size=5, vad_filter=True)
        text = " ".join([s.text for s in segments]).strip()
        os.unlink(tmp_path)

        if not text:
            return {"success": False, "error": "Aucune parole détectée"}

        frames, row = get_dataset_frames(text)
        if frames is not None:
            return {"success": True, "transcription": text, "source": "dataset",
                    "frames": frames, "num_frames": len(frames)}

        lstm_frames = predict_with_lstm(text)
        if lstm_frames:
            return {"success": True, "transcription": text, "source": "lstm",
                    "frames": lstm_frames, "num_frames": len(lstm_frames)}

        return {"success": False, "transcription": text, "error": f"Signe '{text}' non trouvé"}
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.get("/model-info")
async def model_info():
    return {
        "lstm_loaded": lstm_model is not None,
        "num_classes": NUM_CLASSES,
        "vocab_size": len(word_to_id),
        "sample_words": list(word_to_id.keys())[:10]
    }


@app.get("/search/{query}")
async def search(query: str):
    results = df[df['text'].str.contains(query, na=False)]
    return {"results": results[['video_ID', 'text']].to_dict('records')}


@app.get("/dictionary")
async def get_dictionary():
    return df[['video_ID', 'text']].dropna().to_dict('records')


@app.get("/")
async def root():
    return {
        "message": "HandTalk MSL API",
        "total_signs": len(df),
        "mode": "dataset_priority",
        "lstm_model": lstm_model is not None,
        "lstm_classes": NUM_CLASSES
    }