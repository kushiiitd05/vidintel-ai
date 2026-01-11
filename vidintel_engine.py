"""
VidIntel Engine
---------------
This file implements:
- Audio extraction
- Multimodal segmentation
- Emotion fusion (audio + video)
- Chunking
- FAISS / Chroma RAG
- Context-aware summarization
- Chapterization
- Face card generation
"""

import os
import ffmpeg
import numpy as np
import cv2
from typing import List, Dict
from sklearn.metrics.pairwise import cosine_similarity
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from vidintel_models import (
    transcribe_audio,
    embed_texts,
    detect_audio_emotion,
    detect_face_emotion,
    llm_complete
)

# ===========================
# Audio extraction
# ===========================

def extract_audio(video_path):
    audio_path = "audio.wav"
    ffmpeg.input(video_path).output(
        audio_path, ac=1, ar="16000", format="wav"
    ).overwrite_output().run(quiet=True)
    return audio_path

# ===========================
# Transcript + segmentation
# ===========================

def segment_transcript(text: str, window=400):
    words = text.split()
    segments = []
    for i in range(0, len(words), window):
        segments.append(" ".join(words[i:i+window]))
    return segments

# ===========================
# Multimodal Emotion Fusion
# ===========================

def get_video_emotion(video_path):
    cap = cv2.VideoCapture(video_path)
    emotions = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        if frame_count % 30 == 0:  # sample every 30 frames
            emo = detect_face_emotion(frame)
            emotions.append(emo)

    cap.release()

    # average
    final = {}
    for e in emotions:
        for k, v in e.items():
            final[k] = final.get(k, 0) + v

    total = sum(final.values()) + 1e-6
    return {k: v / total for k, v in final.items()}

def fuse_emotions(audio_emo, video_emo):
    fused = {}
    for k in set(audio_emo) | set(video_emo):
        fused[k] = 0.5 * audio_emo.get(k, 0) + 0.5 * video_emo.get(k, 0)
    return fused

# ===========================
# Vector Store (RAG)
# ===========================

class RAGStore:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.db = None

    def index(self, texts: List[str]):
        self.db = Chroma.from_texts(texts, self.embeddings)

    def query(self, question: str):
        docs = self.db.similarity_search(question, k=4)
        return "\n".join([d.page_content for d in docs])

rag_store = RAGStore()

# ===========================
# Summarization + Chapters
# ===========================

CONTEXT_PROMPTS = {
    "lecture": "Summarize as study notes with definitions and examples.",
    "meeting": "Extract decisions, action items and owners.",
    "podcast": "Capture opinions, arguments and emotional tone.",
    "interview": "Extract candidate background and viewpoints.",
    "general": "Provide concise key takeaways."
}

def summarize(transcript, context="general"):
    prompt = f"{CONTEXT_PROMPTS[context]}\n\n{transcript[:12000]}"
    return llm_complete(prompt)

def make_chapters(transcript):
    prompt = f"""
    Split this transcript into chapters.
    Return JSON:
    [{{"start":"MM:SS","title":"...","summary":"..."}}]

    {transcript[:15000]}
    """
    return llm_complete(prompt)

# ===========================
# Face cards
# ===========================

def make_face_cards(segments):
    cards = []
    for i, seg in enumerate(segments):
        cards.append({
            "time": f"{i*2} min",
            "highlight": llm_complete(f"Extract key moment:\n{seg}")
        })
    return cards

# ===========================
# Main pipeline
# ===========================

def process_video(video_path, context="general"):
    audio = extract_audio(video_path)

    transcript = transcribe_audio(audio)
    segments = segment_transcript(transcript)

    # emotions
    audio_emo = detect_audio_emotion(audio)
    video_emo = get_video_emotion(video_path)
    fused_emo = fuse_emotions(
        {e["label"]: e["score"] for e in audio_emo},
        video_emo
    )

    # RAG
    rag_store.index(segments)

    summary = summarize(transcript, context)
    chapters = make_chapters(transcript)
    face_cards = make_face_cards(segments[:10])

    return {
        "transcript": transcript,
        "summary": summary,
        "chapters": chapters,
        "face_cards": face_cards,
        "emotion": fused_emo
    }

def ask_video(question):
    context = rag_store.query(question)
    prompt = f"Answer only using this transcript:\n{context}\n\nQ:{question}"
    return llm_complete(prompt)
