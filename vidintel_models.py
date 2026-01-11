"""
VidIntel Models Layer
--------------------
This file loads and manages all heavy AI models:
- Whisper (speech → text)
- Sentence embeddings
- Audio emotion (wav2vec)
- Face emotion (FER)
- OpenAI / Groq LLM

It auto-detects GPU and falls back to CPU.
"""

import torch
import numpy as np
import cv2
from sentence_transformers import SentenceTransformer
import whisper
from transformers import pipeline
from fer import FER
from openai import OpenAI
from langchain_groq import ChatGroq
import os

# =========================
# Device configuration
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"[VidIntel] Using device: {DEVICE}")

# =========================
# Speech → Text (Whisper)
# =========================
print("[VidIntel] Loading Whisper...")
whisper_model = whisper.load_model("base").to(DEVICE)

def transcribe_audio(audio_path: str) -> str:
    """
    Transcribes audio into text using Whisper.
    """
    result = whisper_model.transcribe(audio_path)
    return result["text"]

# =========================
# Sentence Embeddings
# =========================
print("[VidIntel] Loading Embedding model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2", device=DEVICE)

def embed_texts(texts):
    """
    Convert list of strings to embedding vectors.
    """
    return embedding_model.encode(texts, convert_to_numpy=True)

# =========================
# Audio Emotion (wav2vec)
# =========================
print("[VidIntel] Loading Audio Emotion model...")
audio_emotion_model = pipeline(
    "audio-classification",
    model="superb/wav2vec2-base-superb-er",
    device=0 if DEVICE == "cuda" else -1
)

def detect_audio_emotion(audio_path):
    """
    Returns emotion probabilities from audio.
    """
    return audio_emotion_model(audio_path, top_k=5)

# =========================
# Video Face Emotion (FER)
# =========================
print("[VidIntel] Loading Face Emotion model...")
face_detector = FER(mtcnn=True)

def detect_face_emotion(frame):
    """
    Detect emotion from a video frame.
    Returns dominant emotion + probabilities.
    """
    results = face_detector.detect_emotions(frame)
    if not results:
        return {"neutral": 1.0}
    return results[0]["emotions"]

# =========================
# OpenAI / Groq LLM
# =========================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

openai_client = OpenAI(api_key=OPENAI_API_KEY)

groq_llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model_name="llama3-70b-8192",
    temperature=0.3
)

def llm_complete(prompt: str, use_openai=True) -> str:
    """
    Unified interface to call LLM.
    Uses OpenAI GPT-4o or Groq LLaMA.
    """
    if use_openai:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        return response.choices[0].message.content
    else:
        return groq_llm.invoke(prompt).content
