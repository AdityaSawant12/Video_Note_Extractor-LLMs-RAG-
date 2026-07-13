# 🎥 Video Note Extractor — LLMs + RAG

> Turn any YouTube video into structured AI-powered notes and a searchable knowledge base you can chat with.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?style=flat-square&logo=streamlit)
![LangChain](https://img.shields.io/badge/LangChain-latest-green?style=flat-square)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20DB-orange?style=flat-square)
![Gemini](https://img.shields.io/badge/Gemini-2.5%20Flash-purple?style=flat-square&logo=google)

---

## ✨ Features

- 📡 **Auto Transcript Fetching** — pulls YouTube transcripts via `youtube-transcript-api`
- 🧠 **AI Note Generation** — Gemini 2.5 Flash generates structured study notes (summary, key points, MCQs, interview questions, etc.)
- 💾 **Per-Video Storage** — every video gets its own dedicated folder; nothing is ever overwritten
- 🔍 **RAG-Powered Q&A** — chat with any video using a FAISS vector database and Retrieval-Augmented Generation
- 🤗 **HuggingFace Embeddings** — `sentence-transformers/all-MiniLM-L6-v2` for fast, local embeddings
- 📚 **Video Library** — browse all processed videos, preview notes, download transcripts
- 🎨 **Premium Dark UI** — glassmorphism Streamlit interface with Inter font

---

## 🏗️ Architecture

```
YouTube URL
    │
    ▼
utils/transcript.py ── get_transcript()
    │
    ▼
utils/llm.py ── generate_notes()          ──→  data/videos/<video_id>/notes.txt
    │
    ▼
rag/loader.py + rag/splitter.py
    │
    ▼
rag/embeddings.py (HuggingFace)
    │
    ▼
rag/vector_store.py ── FAISS index        ──→  data/videos/<video_id>/vector_db/
    │
    ▼
rag/pipeline.py ── RAGPipeline(video_id)
    │
    ▼
rag/qa_chain.py ── Gemini 2.5 Flash
    │
    ▼
streamlit_app.py ── 🎈 Streamlit UI
```

---

## 📁 Project Structure

```
Video-Note-Extractor/
├── streamlit_app.py          # Main Streamlit frontend
├── app.py                    # Legacy CLI entry point
├── config/
│   └── settings.py           # Loads GOOGLE_API_KEY from .env
├── rag/
│   ├── pipeline.py           # RAGPipeline — per-video or global
│   ├── qa_chain.py           # Gemini answer generation
│   ├── embeddings.py         # HuggingFace embeddings
│   ├── loader.py             # LangChain TextLoader
│   ├── splitter.py           # RecursiveCharacterTextSplitter
│   └── vector_store.py       # FAISS create/load (global + per-video)
├── utils/
│   ├── transcript.py         # YouTube transcript fetcher
│   ├── llm.py                # Gemini note generator
│   ├── prompts.py            # Note-taking system prompt
│   ├── file_manager.py       # Path helpers per video_id
│   ├── video_manager.py      # videos.json CRUD
│   └── youtube.py            # URL → video_id parser
├── data/
│   └── videos/
│       ├── videos.json       # Registry of all processed videos
│       └── <video_id>/       # Per-video folder (auto-created)
│           ├── transcript.txt
│           ├── notes.txt
│           └── vector_db/    # FAISS index
├── requirements.txt
└── .env                      # ← NOT committed (add your API key here)
```

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/AdityaSawant12/Video_Note_Extractor-LLMs-RAG-.git
cd Video_Note_Extractor-LLMs-RAG-
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up your API key

Create a `.env` file in the root directory:

```
GOOGLE_API_KEY=your_google_gemini_api_key_here
```

> Get your free API key at [Google AI Studio](https://aistudio.google.com/app/apikey)

### 5. Run the app

```bash
streamlit run streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🎮 Usage

1. **🏠 Home** — Paste any YouTube URL and click **Process Video**
   - Transcript is fetched automatically
   - Gemini generates structured notes
   - FAISS vector index is built and saved to `data/videos/<video_id>/`

2. **📚 My Videos** — Browse all processed videos
   - Download notes or transcript for any video
   - Click **💬 Ask AI** to select a video for Q&A

3. **💬 Ask AI** — Chat with the selected video
   - Ask any question; the AI answers only from the video transcript
   - Source chunks are shown in expandable sections

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM | Google Gemini 2.5 Flash |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector DB | FAISS |
| RAG Framework | LangChain |
| Transcript API | `youtube-transcript-api` |
| Frontend | Streamlit |
| Language | Python 3.10+ |

---

## 📄 License

MIT License — free to use and modify.

---

*Built with ❤️ using Gemini, LangChain, and Streamlit*
