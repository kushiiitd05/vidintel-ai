# VidIntel — Multimodal AI Video Intelligence Platform

VidIntel is a **full-stack multimodal AI system** that converts long-form videos (lectures, meetings, podcasts, interviews) into **searchable, summarized, emotionally-aware learning content**.

It combines **speech, vision, language, emotion, and retrieval-augmented generation (RAG)** into a single AI cognition pipeline.

This is not a simple summarizer — it is a **video-to-knowledge engine** designed for EdTech and enterprise learning.

---

## 🚀 What VidIntel Can Do

Upload any video and VidIntel will:

* 🎙 **Transcribe speech** using Whisper
* 🧩 **Segment and chunk the transcript**
* 📚 **Build a vector knowledge base (RAG)**
* 🧠 **Generate context-aware summaries**
* 📑 **Create chapterized video structure**
* 🪪 **Extract key moments (Face Cards)**
* 🎭 **Analyze emotion from audio + video**
* 💬 **Let users chat with the video using AI**

---

## 🧩 System Architecture

```
Video (MP4)
   ↓
Audio Extraction
   ↓
Whisper Speech-to-Text
   ↓
Transcript Chunking
   ↓
Vector Embeddings (Chroma)
   ↓
LLM Agents (Summarizer, Chapterizer, Chatbot)
   ↓
Emotion Engine (Audio + Vision)
   ↓
Weighted Fusion
   ↓
Streamlit Web Interface
```

---

## 🧠 Context-Aware Intelligence

VidIntel adapts its reasoning based on **video type**:

| Mode      | AI Behavior                                          |
| --------- | ---------------------------------------------------- |
| Lecture   | Extracts concepts, definitions, exam-relevant points |
| Meeting   | Finds decisions, action items, responsibilities      |
| Podcast   | Tracks opinions, arguments, emotional flow           |
| Interview | Extracts background, viewpoints, notable quotes      |
| General   | Produces concise key takeaways                       |

This ensures the AI behaves differently for **education vs business vs media**.

---

## 🎭 Multimodal Emotion Analysis

VidIntel computes emotion from:

* **Audio prosody** (wav2vec – tone, pitch, stress)
* **Facial expressions** (FER – visual emotion)

These are fused using equal weight:

```
Final Emotion = 50% Audio + 50% Video
```

This enables emotional understanding such as:

* Engagement
* Confusion
* Stress
* Excitement

Emotion is aligned with **video segments and chapters**.

---

## 💬 Transcript-Grounded RAG Chat

VidIntel uses **Retrieval-Augmented Generation (RAG)** so the AI:

1. Searches the transcript vector database
2. Retrieves relevant segments
3. Answers **only using video content**

This prevents hallucinations and ensures **trustworthy educational responses**.

---

## 🛠 Technology Stack

* **Frontend:** Streamlit
* **Speech Recognition:** Whisper
* **LLMs:** OpenAI GPT-4o + Groq LLaMA-70B
* **Embeddings:** Sentence-Transformers
* **Vector Database:** Chroma
* **Audio Emotion:** wav2vec
* **Video Emotion:** FER (Facial Expression Recognition)
* **Vision:** OpenCV

---

## ▶️ How to Run

### 1️⃣ Install dependencies

```bash
pip install streamlit openai whisper sentence-transformers transformers fer \
            langchain langchain-community langchain-groq \
            ffmpeg-python opencv-python scikit-learn torch
```

### 2️⃣ Set API keys

```bash
export OPENAI_API_KEY=your_openai_key
export GROQ_API_KEY=your_groq_key
```

### 3️⃣ Run the application

```bash
streamlit run vidintel_app.py
```

---

## 🧪 Demo Workflow

1. Upload a video (MP4)
2. Choose context mode (Lecture / Meeting / Podcast / Interview / General)
3. Click **Run Analysis**
4. Explore:

   * Summary
   * Chapters
   * Face Cards
   * Emotion chart
5. Ask questions like:

   > “What did the speaker say about inflation?”
   > “What was decided in this meeting?”

---

## 🎯 Why This Project Is Valuable

VidIntel demonstrates:

* Multimodal AI (speech + vision + language + emotion)
* LLM agent orchestration
* RAG-based knowledge systems
* Real-world EdTech & enterprise AI architecture

This is the same class of system used in:

* AI meeting assistants
* Lecture analyzers
* Corporate knowledge engines

---

## 👨‍💻 Author

**Kush Tokas && Team** 
CSAI | AI & Full-Stack Engineering

