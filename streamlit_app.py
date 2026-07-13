# streamlit_app.py
# Full-stack Streamlit frontend for the Video Note Extractor RAG pipeline.

import os
import streamlit as st

from utils.transcript import get_transcript, extract_video_id
from utils.llm import generate_notes
from utils.file_manager import (
    create_video_folder,
    transcript_path,
    notes_path,
)
from utils.video_manager import (
    load_videos,
    save_video,
    get_video_by_id,
    video_is_processed,
)
from rag.embeddings import get_embedding_model
from rag.loader import load_transcript
from rag.splitter import split_documents
from rag.vector_store import create_vector_store_for_video
from rag.pipeline import RAGPipeline

# ---------------------------------------------------
# Page Configuration
# ---------------------------------------------------

st.set_page_config(
    page_title="Video Note Extractor using AI",
    page_icon="🎥",
    layout="wide"
)

# ---------------------------------------------------
# Custom CSS — premium dark UI
# ---------------------------------------------------

st.markdown("""
<style>
/* ── Google font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Global background ── */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    min-height: 100vh;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.04);
    border-right: 1px solid rgba(255,255,255,0.08);
    backdrop-filter: blur(12px);
}

/* ── Main card ── */
.main-card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 16px;
    padding: 1.8rem 2rem;
    backdrop-filter: blur(10px);
    margin-bottom: 1.2rem;
}

/* ── Video cards ── */
.video-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    transition: border-color 0.2s, box-shadow 0.2s;
}
.video-card:hover {
    border-color: rgba(130,100,255,0.5);
    box-shadow: 0 0 18px rgba(130,100,255,0.15);
}

/* ── Chat bubbles ── */
.chat-user {
    background: linear-gradient(135deg, #6c63ff 0%, #8b5cf6 100%);
    color: #fff;
    border-radius: 16px 16px 4px 16px;
    padding: 0.75rem 1.1rem;
    margin: 0.4rem 0;
    max-width: 80%;
    margin-left: auto;
    font-size: 0.95rem;
}
.chat-ai {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.1);
    color: #e2e8f0;
    border-radius: 16px 16px 16px 4px;
    padding: 0.75rem 1.1rem;
    margin: 0.4rem 0;
    max-width: 90%;
    font-size: 0.95rem;
}

/* ── Hero title ── */
.hero-title {
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.2rem;
}
.hero-sub {
    color: rgba(255,255,255,0.55);
    font-size: 1.05rem;
    margin-bottom: 1.8rem;
}

/* ── Badges ── */
.badge {
    display: inline-block;
    padding: 0.25rem 0.7rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-right: 0.4rem;
}
.badge-purple { background: rgba(139,92,246,0.25); color: #a78bfa; border: 1px solid rgba(139,92,246,0.4); }
.badge-blue   { background: rgba(96,165,250,0.20); color: #60a5fa; border: 1px solid rgba(96,165,250,0.35); }
.badge-green  { background: rgba(52,211,153,0.20); color: #34d399; border: 1px solid rgba(52,211,153,0.35); }

/* ── Section divider ── */
.divider { border: none; border-top: 1px solid rgba(255,255,255,0.08); margin: 1.5rem 0; }

/* ── Notes output ── */
.notes-box {
    background: rgba(0,0,0,0.3);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 1.5rem;
    color: #e2e8f0;
    font-size: 0.92rem;
    line-height: 1.7;
}

/* ── Metric mini-card ── */
.metric-row { display: flex; gap: 1rem; margin-top: 0.5rem; flex-wrap: wrap; }
.metric-card {
    flex: 1;
    min-width: 120px;
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    text-align: center;
}
.metric-card .metric-value { font-size: 1.5rem; font-weight: 700; color: #a78bfa; }
.metric-card .metric-label { font-size: 0.72rem; color: rgba(255,255,255,0.45); text-transform: uppercase; letter-spacing: 0.08em; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# Session State Initialisation
# ---------------------------------------------------

if "selected_video_id" not in st.session_state:
    st.session_state.selected_video_id = None

if "pipeline_cache" not in st.session_state:
    st.session_state.pipeline_cache = {}   # video_id → RAGPipeline

if "chat_history" not in st.session_state:
    st.session_state.chat_history = {}     # video_id → list of {role, content}

if "embedding_model" not in st.session_state:
    st.session_state.embedding_model = None

# ---------------------------------------------------
# Helper — lazy-load shared embedding model
# ---------------------------------------------------

@st.cache_resource(show_spinner="Loading embedding model…")
def get_cached_embedding_model():
    return get_embedding_model()

# ---------------------------------------------------
# Helper — build / retrieve per-video RAGPipeline
# ---------------------------------------------------

def get_pipeline(video_id: str) -> RAGPipeline:
    if video_id not in st.session_state.pipeline_cache:
        with st.spinner("Loading RAG pipeline for this video…"):
            st.session_state.pipeline_cache[video_id] = RAGPipeline(video_id=video_id)
    return st.session_state.pipeline_cache[video_id]

# ---------------------------------------------------
# Helper — full video processing flow
# ---------------------------------------------------

def process_video(youtube_url: str):
    """
    1. Extract video_id
    2. Fetch transcript
    3. Generate notes (Gemini)
    4. Save transcript + notes to data/videos/<video_id>/
    5. Build + save per-video FAISS index
    6. Register video in videos.json
    Returns (video_id, title, notes) or raises on error.
    """
    # ── Step 1: extract video_id ──────────────────────────────────────
    video_id = extract_video_id(youtube_url)
    if not video_id:
        raise ValueError("Could not extract a valid video ID from the URL.")

    # ── Step 2: create per-video folder ───────────────────────────────
    folder = create_video_folder(video_id)

    # ── Step 3: fetch transcript ──────────────────────────────────────
    progress = st.progress(0, text="📡 Fetching transcript from YouTube…")
    transcript_text = get_transcript(youtube_url)
    progress.progress(25, text="✅ Transcript fetched!")

    # ── Step 4: save transcript ───────────────────────────────────────
    t_path = transcript_path(video_id)
    with open(t_path, "w", encoding="utf-8") as f:
        f.write(transcript_text)

    # ── Step 5: generate notes ────────────────────────────────────────
    progress.progress(35, text="🧠 Generating AI notes with Gemini…")
    notes = generate_notes(transcript_text)

    # ── Step 6: save notes ────────────────────────────────────────────
    n_path = notes_path(video_id)
    with open(n_path, "w", encoding="utf-8") as f:
        f.write(notes)

    # ── Step 7: build FAISS index ─────────────────────────────────────
    progress.progress(60, text="🔢 Building vector database…")
    embedding_model = get_cached_embedding_model()
    docs = load_transcript(t_path)
    chunks = split_documents(docs)
    create_vector_store_for_video(chunks, embedding_model, video_id)
    progress.progress(90, text="💾 Saving vector database…")

    # ── Step 8: derive a human-readable title from the first line of notes ──
    lines = [l.strip() for l in notes.splitlines() if l.strip()]
    raw_title = lines[0] if lines else f"Video {video_id}"
    title = raw_title.lstrip("#").strip()[:80]  # remove markdown heading markers

    # ── Step 9: register in videos.json ──────────────────────────────
    save_video(title, video_id, youtube_url)

    # ── Invalidate cached pipeline for this video (fresh index) ──────
    if video_id in st.session_state.pipeline_cache:
        del st.session_state.pipeline_cache[video_id]

    progress.progress(100, text="🎉 Done!")

    return video_id, title, notes


# ===================================================================
# Sidebar
# ===================================================================

st.sidebar.markdown("""
<div style='text-align:center; padding: 1rem 0 0.5rem;'>
    <span style='font-size:2.2rem;'>🎥</span>
    <div style='font-size:1.1rem; font-weight:700; color:#a78bfa; margin-top:0.3rem;'>
        Video Note Extractor
    </div>
    <div style='font-size:0.75rem; color:rgba(255,255,255,0.4); margin-top:0.15rem;'>
        powered by Gemini 2.5 Flash
    </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "📚 My Videos", "💬 Ask AI"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")

# Show currently selected video in sidebar
if st.session_state.selected_video_id:
    vid = get_video_by_id(st.session_state.selected_video_id)
    if vid:
        st.sidebar.markdown(f"""
        <div style='background:rgba(139,92,246,0.15);border:1px solid rgba(139,92,246,0.3);
                    border-radius:10px;padding:0.8rem;font-size:0.82rem;'>
            <div style='color:#a78bfa;font-weight:600;margin-bottom:0.3rem;'>🎯 Selected Video</div>
            <div style='color:#e2e8f0;'>{vid['title']}</div>
            <div style='color:rgba(255,255,255,0.35);font-size:0.72rem;margin-top:0.3rem;'>{vid['processed_date']}</div>
        </div>
        """, unsafe_allow_html=True)
    if st.sidebar.button("✖ Clear Selection", use_container_width=True):
        st.session_state.selected_video_id = None
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style='font-size:0.78rem; color:rgba(255,255,255,0.35); padding:0 0.2rem;'>
Built with<br>
🔷 Gemini 2.5 Flash &nbsp;·&nbsp; 🔗 LangChain<br>
📦 FAISS &nbsp;·&nbsp; 🤗 HuggingFace &nbsp;·&nbsp; 🎈 Streamlit
</div>
""", unsafe_allow_html=True)


# ===================================================================
# 🏠 HOME PAGE
# ===================================================================

if page == "🏠 Home":

    st.markdown('<div class="hero-title">🎥 Video Note Extractor</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Turn any YouTube video into structured AI-powered notes and a searchable knowledge base</div>', unsafe_allow_html=True)

    # Feature badges
    st.markdown("""
    <span class="badge badge-purple">🧠 Gemini 2.5 Flash</span>
    <span class="badge badge-blue">🔍 RAG Pipeline</span>
    <span class="badge badge-green">💾 FAISS Vector DB</span>
    <span class="badge badge-purple">📚 Per-Video Storage</span>
    """, unsafe_allow_html=True)

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    # ── Input area ───────────────────────────────────────────────────
    with st.container():
        st.markdown('<div class="main-card">', unsafe_allow_html=True)
        st.markdown("### 🔗 Paste a YouTube URL")

        youtube_url = st.text_input(
            "YouTube URL",
            placeholder="https://www.youtube.com/watch?v=... or https://youtu.be/...",
            label_visibility="collapsed"
        )

        col1, col2 = st.columns([3, 1])
        with col1:
            process_btn = st.button("🚀 Process Video", use_container_width=True, type="primary")
        with col2:
            st.markdown("""
            <div style='font-size:0.75rem;color:rgba(255,255,255,0.35);padding-top:0.6rem;text-align:center;'>
            Each video is stored separately
            </div>""", unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    # ── Processing logic ─────────────────────────────────────────────
    if process_btn:
        if not youtube_url.strip():
            st.error("⚠️ Please enter a YouTube URL.")
        else:
            # Quick validation
            vid_id_check = extract_video_id(youtube_url)
            if not vid_id_check:
                st.error("❌ Invalid YouTube URL. Please enter a valid YouTube link.")
            else:
                # Check if already processed
                already_done = video_is_processed(vid_id_check)
                if already_done:
                    st.info(
                        f"ℹ️ This video (`{vid_id_check}`) was already processed. "
                        "Re-processing will refresh its transcript, notes, and vector index."
                    )

                try:
                    video_id, title, notes = process_video(youtube_url)

                    st.success(f"✅ **{title}** processed and saved successfully!")

                    # ── Show generated notes ──────────────────────────
                    st.markdown("---")
                    st.markdown("### 📋 AI-Generated Notes")

                    tab1, tab2 = st.tabs(["📝 Formatted Notes", "📄 Raw Text"])

                    with tab1:
                        st.markdown(f'<div class="notes-box">', unsafe_allow_html=True)
                        st.markdown(notes)
                        st.markdown('</div>', unsafe_allow_html=True)

                    with tab2:
                        st.code(notes, language="markdown")

                    # ── Offer download ────────────────────────────────
                    st.download_button(
                        label="⬇️ Download Notes (.md)",
                        data=notes,
                        file_name=f"{video_id}_notes.md",
                        mime="text/markdown",
                        use_container_width=True
                    )

                    # ── CTA to Ask AI ─────────────────────────────────
                    st.markdown("---")
                    st.markdown("### 💬 Ready to Chat?")
                    st.markdown(
                        f"Your video has been indexed. Head to **Ask AI** to ask questions about it."
                    )
                    if st.button("💬 Go to Ask AI →", use_container_width=True):
                        st.session_state.selected_video_id = video_id
                        st.rerun()

                except ValueError as ve:
                    st.error(f"❌ {ve}")
                except Exception as e:
                    st.error(f"❌ An error occurred: {e}")
                    with st.expander("🔍 Error details"):
                        import traceback
                        st.code(traceback.format_exc())

    # ── How it works ─────────────────────────────────────────────────
    else:
        st.markdown("### ⚙️ How It Works")
        cols = st.columns(4)
        steps = [
            ("1️⃣", "Paste URL", "Drop any YouTube link into the box above"),
            ("2️⃣", "Fetch Transcript", "We pull the full transcript via YouTube API"),
            ("3️⃣", "Generate Notes", "Gemini 2.5 Flash creates structured study notes"),
            ("4️⃣", "Index & Chat", "FAISS indexes the transcript so you can Q&A it"),
        ]
        for col, (icon, title, desc) in zip(cols, steps):
            with col:
                st.markdown(f"""
                <div class="main-card" style="text-align:center;">
                    <div style="font-size:1.8rem;">{icon}</div>
                    <div style="font-weight:600;color:#a78bfa;margin:0.4rem 0 0.2rem;">{title}</div>
                    <div style="font-size:0.82rem;color:rgba(255,255,255,0.5);">{desc}</div>
                </div>""", unsafe_allow_html=True)


# ===================================================================
# 📚 MY VIDEOS PAGE
# ===================================================================

elif page == "📚 My Videos":

    st.markdown('<div class="hero-title">📚 My Videos</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">All your processed videos — each stored in its own folder, accessible anytime</div>', unsafe_allow_html=True)

    videos = load_videos()

    if not videos:
        st.markdown("""
        <div class="main-card" style="text-align:center;padding:3rem;">
            <div style="font-size:3rem;">🎬</div>
            <div style="font-size:1.2rem;font-weight:600;color:#a78bfa;margin:0.8rem 0 0.4rem;">No videos yet</div>
            <div style="color:rgba(255,255,255,0.45);">
                Go to <strong>🏠 Home</strong> and paste a YouTube URL to get started.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Stats bar
        st.markdown(f"""
        <div class="metric-row" style="margin-bottom:1.5rem;">
            <div class="metric-card">
                <div class="metric-value">{len(videos)}</div>
                <div class="metric-label">Videos Processed</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        for video in reversed(videos):   # newest first
            vid_id   = video["video_id"]
            title    = video["title"]
            url      = video["youtube_url"]
            date     = video["processed_date"]
            indexed  = video_is_processed(vid_id)

            # Notes preview
            n_path = notes_path(vid_id)
            has_notes = os.path.exists(n_path)

            col_info, col_actions = st.columns([4, 1])

            with col_info:
                st.markdown(f"""
                <div class="video-card">
                    <div style="font-size:1.05rem;font-weight:600;color:#e2e8f0;margin-bottom:0.4rem;">
                        🎬 {title}
                    </div>
                    <div style="font-size:0.8rem;color:rgba(255,255,255,0.4);margin-bottom:0.5rem;">
                        🔑 <code style="color:#a78bfa;">{vid_id}</code>
                        &nbsp;&nbsp;📅 {date}
                    </div>
                    <div style="font-size:0.8rem;">
                        <a href="{url}" target="_blank"
                           style="color:#60a5fa;text-decoration:none;">
                            🔗 {url[:60]}{"…" if len(url)>60 else ""}
                        </a>
                    </div>
                    <div style="margin-top:0.6rem;">
                        {"<span class='badge badge-green'>✅ Indexed</span>" if indexed else "<span class='badge badge-blue'>⚠️ Not indexed</span>"}
                        {"<span class='badge badge-purple'>📝 Notes saved</span>" if has_notes else ""}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with col_actions:
                # Select for Q&A
                is_selected = st.session_state.selected_video_id == vid_id
                btn_label = "✅ Selected" if is_selected else "💬 Ask AI"
                if indexed:
                    if st.button(btn_label, key=f"select_{vid_id}", use_container_width=True,
                                 type="primary" if is_selected else "secondary"):
                        st.session_state.selected_video_id = vid_id
                        # Pre-init chat history for this video
                        if vid_id not in st.session_state.chat_history:
                            st.session_state.chat_history[vid_id] = []
                        st.rerun()

                # View / download notes
                if has_notes:
                    with open(n_path, "r", encoding="utf-8") as nf:
                        note_content = nf.read()
                    st.download_button(
                        "⬇️ Notes",
                        data=note_content,
                        file_name=f"{vid_id}_notes.md",
                        mime="text/markdown",
                        key=f"dl_{vid_id}",
                        use_container_width=True
                    )

                # View transcript
                t_path = transcript_path(vid_id)
                if os.path.exists(t_path):
                    with open(t_path, "r", encoding="utf-8") as tf:
                        transcript_content = tf.read()
                    st.download_button(
                        "📄 Transcript",
                        data=transcript_content,
                        file_name=f"{vid_id}_transcript.txt",
                        mime="text/plain",
                        key=f"dlt_{vid_id}",
                        use_container_width=True
                    )

            # Notes preview expander
            if has_notes:
                with st.expander(f"👁️ Preview notes — {title}"):
                    with open(n_path, "r", encoding="utf-8") as nf:
                        preview = nf.read()
                    st.markdown(preview[:3000] + ("…" if len(preview) > 3000 else ""))


# ===================================================================
# 💬 ASK AI PAGE
# ===================================================================

elif page == "💬 Ask AI":

    st.markdown('<div class="hero-title">💬 Ask AI</div>', unsafe_allow_html=True)

    # ── No video selected ─────────────────────────────────────────────
    if not st.session_state.selected_video_id:
        st.markdown("""
        <div class="main-card" style="text-align:center;padding:3rem;">
            <div style="font-size:3rem;">🎯</div>
            <div style="font-size:1.2rem;font-weight:600;color:#a78bfa;margin:0.8rem 0 0.4rem;">
                No video selected
            </div>
            <div style="color:rgba(255,255,255,0.45);">
                Go to <strong>📚 My Videos</strong> and click <strong>💬 Ask AI</strong>
                next to a video, or process a new video from the <strong>🏠 Home</strong> page.
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        video_id = st.session_state.selected_video_id
        vid = get_video_by_id(video_id)

        # Validate the selected video still exists / is indexed
        if not vid or not video_is_processed(video_id):
            st.error("❌ Selected video is no longer available. Please select another video.")
            st.session_state.selected_video_id = None
            st.stop()

        # ── Header ───────────────────────────────────────────────────
        st.markdown(f"""
        <div class="main-card" style="padding:1.2rem 1.5rem;">
            <div style="display:flex;align-items:center;gap:0.8rem;">
                <div style="font-size:2rem;">🎬</div>
                <div>
                    <div style="font-weight:700;font-size:1.1rem;color:#e2e8f0;">{vid['title']}</div>
                    <div style="font-size:0.78rem;color:rgba(255,255,255,0.35);">
                        {vid['processed_date']} &nbsp;·&nbsp;
                        <a href="{vid['youtube_url']}" target="_blank" style="color:#60a5fa;">
                            View on YouTube ↗
                        </a>
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Init chat history for this video ─────────────────────────
        if video_id not in st.session_state.chat_history:
            st.session_state.chat_history[video_id] = []

        chat = st.session_state.chat_history[video_id]

        # ── Chat history display ──────────────────────────────────────
        if not chat:
            st.markdown("""
            <div style="text-align:center;padding:2.5rem 0;color:rgba(255,255,255,0.3);">
                <div style="font-size:2rem;">💬</div>
                <div style="margin-top:0.5rem;font-size:0.9rem;">
                    Ask anything about this video — the AI will only answer from the transcript.
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            for msg in chat:
                if msg["role"] == "user":
                    st.markdown(f'<div class="chat-user">🧑 {msg["content"]}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="chat-ai">🤖 {msg["content"]}</div>', unsafe_allow_html=True)
                    # Show sources if present
                    if "sources" in msg and msg["sources"]:
                        with st.expander("📌 Source chunks used"):
                            for i, src in enumerate(msg["sources"], 1):
                                st.markdown(f"**Chunk {src.metadata.get('chunk_id', i)}**")
                                st.markdown(
                                    f"> {src.page_content[:300]}{'…' if len(src.page_content)>300 else ''}"
                                )
                                st.markdown("---")
                    # Show metrics
                    if "response_time" in msg:
                        st.markdown(f"""
                        <div style='font-size:0.72rem;color:rgba(255,255,255,0.3);
                                    margin:-0.5rem 0 0.8rem;padding-left:0.5rem;'>
                            ⏱ {msg['response_time']}s &nbsp;·&nbsp;
                            📦 {msg.get('retrieved_chunks',0)} chunks &nbsp;·&nbsp;
                            🤖 {msg.get('model','')}
                        </div>
                        """, unsafe_allow_html=True)

        st.markdown("<hr class='divider'>", unsafe_allow_html=True)

        # ── Input area ────────────────────────────────────────────────
        col_input, col_btn, col_clear = st.columns([5, 1, 1])

        with col_input:
            question = st.text_input(
                "question",
                placeholder="Ask a question about the video…",
                label_visibility="collapsed",
                key="qa_input"
            )
        with col_btn:
            ask_btn = st.button("Ask →", use_container_width=True, type="primary")
        with col_clear:
            if st.button("🗑 Clear", use_container_width=True):
                st.session_state.chat_history[video_id] = []
                st.rerun()

        # ── Q&A logic ─────────────────────────────────────────────────
        if ask_btn or (question and st.session_state.get("_last_q") != question):
            if question.strip():
                st.session_state["_last_q"] = question

                # Append user message
                chat.append({"role": "user", "content": question})

                try:
                    pipeline = get_pipeline(video_id)

                    with st.spinner("🤔 Thinking…"):
                        result = pipeline.ask(question)

                    # Append AI message with metadata
                    chat.append({
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                        "retrieved_chunks": result["retrieved_chunks"],
                        "response_time": result["response_time"],
                        "model": result["model"]
                    })

                except FileNotFoundError as fe:
                    chat.append({
                        "role": "assistant",
                        "content": f"❌ {fe}"
                    })
                except Exception as e:
                    chat.append({
                        "role": "assistant",
                        "content": f"❌ Error: {e}"
                    })

                st.rerun()