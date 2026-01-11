"""
VidIntel Streamlit App
---------------------
Frontend for the multimodal AI video cognition system.

Features exposed in UI:
- Upload MP4 or use local video
- Run full AI pipeline
- View transcript, summary, chapters
- Face cards (key moments)
- Emotion distribution (audio + video weighted)
- Transcript-grounded RAG chatbot
"""

import streamlit as st
import os
import json
from vidintel_engine import process_video, ask_video

# =========================
# Page setup
# =========================
st.set_page_config(
    page_title="VidIntel – AI Video Cognition",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 VidIntel: Multimodal AI Video Analyzer")
st.caption(
    "Summarization • Chapterization • Emotion Analysis • Transcript-grounded AI Chat"
)

# =========================
# Sidebar controls
# =========================
with st.sidebar:
    st.header("🎬 Video Input")

    uploaded_video = st.file_uploader(
        "Upload a video (MP4)",
        type=["mp4"]
    )

    context_mode = st.selectbox(
        "Video Context",
        ["general", "lecture", "meeting", "podcast", "interview"],
        help="Controls how the LLM summarizes and reasons about the video"
    )

    run_button = st.button("🚀 Run Full Analysis")

# =========================
# Session state
# =========================
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

if "video_path" not in st.session_state:
    st.session_state.video_path = None

# =========================
# Handle upload
# =========================
if uploaded_video:
    video_path = "uploaded_video.mp4"
    with open(video_path, "wb") as f:
        f.write(uploaded_video.read())
    st.session_state.video_path = video_path

# =========================
# Layout
# =========================
if st.session_state.video_path:
    col1, col2 = st.columns([2, 1])

    with col1:
        st.video(st.session_state.video_path)

    with col2:
        st.success("Video loaded successfully")
        st.write(f"**Context mode:** `{context_mode}`")

# =========================
# Run analysis
# =========================
if run_button and st.session_state.video_path:
    with st.status("🔍 Running AI analysis pipeline...", expanded=True) as status:
        st.write("🎵 Extracting audio")
        st.write("🗣 Transcribing speech (Whisper)")
        st.write("🧠 Segmenting transcript")
        st.write("🎭 Analyzing emotions (audio + video)")
        st.write("📚 Building RAG index")
        st.write("📝 Generating summary & chapters")

        result = process_video(
            st.session_state.video_path,
            context=context_mode
        )

        st.session_state.analysis_result = result

        status.update(
            label="✅ Analysis complete",
            state="complete",
            expanded=False
        )

# =========================
# Results display
# =========================
if st.session_state.analysis_result:
    result = st.session_state.analysis_result

    tab_summary, tab_chapters, tab_cards, tab_chat, tab_emotion = st.tabs(
        ["📝 Summary", "📑 Chapters", "🪪 Face Cards", "💬 AI Chat", "🎭 Emotion"]
    )

    # -------------------------
    # Summary
    # -------------------------
    with tab_summary:
        st.subheader("Context-aware Summary")
        st.markdown(result["summary"])

    # -------------------------
    # Chapters
    # -------------------------
    with tab_chapters:
        st.subheader("Auto-generated Chapters")
        try:
            chapters = json.loads(result["chapters"])
            for chap in chapters:
                with st.expander(f"{chap.get('start', '00:00')} – {chap.get('title', 'Chapter')}"):
                    st.write(chap.get("summary", ""))
        except Exception:
            st.warning("Chapters could not be parsed as structured JSON.")
            st.text(result["chapters"])

    # -------------------------
    # Face Cards
    # -------------------------
    with tab_cards:
        st.subheader("Key Moments (Face Cards)")
        for card in result["face_cards"]:
            with st.container():
                st.markdown(f"**⏱ {card['time']}**")
                st.write(card["highlight"])
                st.divider()

    # -------------------------
    # RAG Chat
    # -------------------------
    with tab_chat:
        st.subheader("Ask the Video (Transcript-grounded)")
        user_q = st.chat_input("Ask something about the video...")

        if user_q:
            with st.chat_message("user"):
                st.write(user_q)

            with st.chat_message("assistant"):
                answer = ask_video(user_q)
                st.write(answer)

    # -------------------------
    # Emotion
    # -------------------------
    with tab_emotion:
        st.subheader("Weighted Emotion Analysis")
        st.caption("50% audio prosody + 50% facial emotion")

        emo = result["emotion"]
        if emo:
            st.bar_chart(emo)
        else:
            st.info("No emotion data available")

else:
    st.info("Upload a video and run analysis to see results.")
