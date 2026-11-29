# ⚖️ NyayaSetu — Legal Document Intelligence Platform

[![Live App](https://img.shields.io/badge/Live%20App-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://nyaya-setu-ruby.vercel.app)
[![API Docs](https://img.shields.io/badge/API%20Docs-Hugging%20Face%20Spaces-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://dattaraj14-nyayasetu-api.hf.space/docs)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic%20RAG-1C3C3C?style=for-the-badge)](https://www.langchain.com/langgraph)
[![React](https://img.shields.io/badge/React%20%2B%20Vite-TypeScript-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://vitejs.dev/)

**NyayaSetu** is a full-stack, multilingual legal document intelligence platform built for analyzing Indian legal filings, court orders, contracts, and scanned PDFs. It combines **legal-structure-aware parsing**, **English/Hindi/Marathi OCR**, **hybrid dense + sparse retrieval (`BAAI/bge-m3` + FAISS + BM25)**, and an **8-stage LangGraph verification pipeline** that streams grounded, citation-backed answers and structured legal briefs in real time.

---

## 🌐 Live Deployment

| Service | Platform | URL |
| :--- | :--- | :--- |
| **Web Application (Frontend)** | Vercel | https://nyaya-setu-ruby.vercel.app |
| **REST API & SSE Streaming (Backend)** | Hugging Face Spaces | https://dattaraj14-nyayasetu-api.hf.space |
| **Interactive API Docs (Swagger UI)** | Hugging Face Spaces | https://dattaraj14-nyayasetu-api.hf.space/docs |

> **Note on Free-Tier Hosting:** The backend runs on a Hugging Face Space (`ZeroGPU` free tier). If the Space has been idle, the first request may take ~20–30 seconds to wake the container from sleep. Uploaded files and vector indexes are stored in ephemeral container storage and reset on Space restarts.

---

## ✨ Key Features

* **Multilingual PDF & OCR Pipeline:** Automatically detects native text vs. scanned image pages using PyMuPDF and falls back to Tesseract OCR with **English (`eng`), Hindi (`hin`), and Marathi (`mar`)** language packs.
* **Legal-Structure-Aware Chunking:** Detects document sections and paragraphs before chunking so legal clauses, recitals, and operative orders stay contextually intact.
* **Hybrid Retrieval (Dense + Lexical RRF):** Indexes document chunks with 1024-dimensional **`BAAI/bge-m3`** multilingual embeddings in **FAISS**, fused with **BM25** keyword scoring via Reciprocal Rank Fusion (RRF).
* **8-Stage LangGraph Verification Pipeline:** Streams live execution status across every stage of reasoning:
  ```text
  routing → analyzing → retrieving → reranking → grading → generating → verifying → finalizing
  ```
* **Evidence Inspector:** Pairs every generated answer with exact supporting document passages, page numbers, and verified claims so counsel can audit responses directly against source text.
* **Structured Brief & Export:** Generates structured legal summaries for uploaded documents and supports direct file export.
* **Resilient Multi-Model LLM Failover:** Uses **Groq** (`openai/gpt-oss-120b` with `openai/gpt-oss-20b` fallback) for sub-5-second responses, with automatic failover to **Google Gemini** (`google-genai`) and configurable `QA_ECONOMY_MODE`.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    UI["React + Vite + TypeScript\n(Vercel)"]
    API["FastAPI + Uvicorn\n(HF Spaces / Gradio Wrapper)"]
    ING["PDF Detector + PyMuPDF\n+ Tesseract OCR (eng/hin/mar)"]
    VEC["Hybrid Index\nFAISS (BAAI/bge-m3) + BM25"]
    LG["LangGraph Verification Graph\n8-Stage Pipeline + SQLite Checkpointer"]
    LLM["LLM Router\nGroq Primary/Fallback + Gemini Backup"]
    DB["SQLite / SQLAlchemy Async\nDocuments, Chunks & Summaries"]

    UI <-->|"HTTPS REST & SSE Stream"| API
    API --> ING --> VEC
    API --> DB
    API --> LG
    LG <--> VEC
    LG <--> LLM
```

---

## 🛠️ Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React, TypeScript, Vite, Tailwind CSS / Custom Styling, Server-Sent Events (SSE) |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2, SQLAlchemy (Async), `aiosqlite`, `structlog` |
| **Agentic RAG** | LangGraph, `langgraph-checkpoint-sqlite`, Hybrid RRF Retrieval |
| **Embeddings & Search** | `sentence-transformers` (`BAAI/bge-m3`), `faiss-cpu`, `rank-bm25` |
| **LLM Providers** | Groq API (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`), Google GenAI (`google-genai`) |
| **PDF & OCR** | PyMuPDF (`fitz`), `pytesseract`, Tesseract OCR (`eng`, `hin`, `mar`), Poppler, Pillow |
| **NLP & Evaluation** | spaCy, `langdetect`, `rouge-score`, `bert-score`, NLTK, `pytest` |
| **Deployment** | Vercel (Frontend), Hugging Face Spaces (FastAPI mounted via `space_app.py` + `packages.txt`) |

---

## 📡 API Reference

Interactive documentation is available at [`/docs`](https://dattaraj14-nyayasetu-api.hf.space/docs).

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Root service metadata |
| `GET` | `/api` | Backend health check |
| `POST` | `/api/documents/upload` | Upload a legal PDF (text or scanned) for extraction and chunking |
| `GET` | `/api/documents/` | List all uploaded documents |
| `GET` | `/api/documents/{document_id}` | Fetch document metadata, pages, and detected sections |
| `DELETE` | `/api/documents/{document_id}` | Delete a document and its associated data |
| `POST` | `/api/documents/{document_id}/index` | Generate `BAAI/bge-m3` embeddings and build the FAISS + BM25 index |
| `POST` | `/api/documents/{document_id}/summarize` | Generate a structured legal brief |
| `GET` | `/api/documents/{document_id}/summaries` | List generated summaries for a document |
| `GET` | `/api/documents/{document_id}/summaries/export` | Export a structured document brief |
| `POST` | `/api/chat/{document_id}` | Run synchronous LangGraph document Q&A |
| `POST` | `/api/chat/{document_id}/stream` | Stream live LangGraph pipeline states, answer, and evidence citations |

---

## 📂 Repository Structure

```text
NyayaSetu/
├── backend/
│   ├── app/
│   │   ├── api/            # FastAPI route handlers (health, documents, summaries, chat)
│   │   ├── core/           # Configuration, logging, security, database setup
│   │   ├── models/         # SQLAlchemy ORM models & Pydantic schemas
│   │   ├── services/       # PDF/OCR, legal chunking, BGE-M3/FAISS/BM25, LangGraph & LLM router
│   │   └── main.py         # FastAPI application entrypoint & CORS middleware
│   ├── requirements.txt    # Python dependencies
│   └── ...
├── frontend/
│   ├── src/                # React + TypeScript workspace (Q&A, Evidence Inspector, Briefs)
│   ├── package.json        # Vite & frontend dependencies
│   └── vite.config.ts      # Vite build configuration
├── .gitignore
└── README.md
```

---

## 💻 Local Development Setup

### Prerequisites

* **Python 3.11+** (tested on Python 3.12)
* **Node.js 20+** and `npm`
* **Tesseract OCR** installed on your system with English (`eng`), Hindi (`hin`), and Marathi (`mar`) language data
* API keys for **Groq** and/or **Google Gemini**

### 1. Clone the Repository

```bash
git clone [https://github.com/Dattaraj14/NyayaSetu.git](https://github.com/Dattaraj14/NyayaSetu.git)
cd NyayaSetu
```

### 2. Backend Setup

```bash
cd backend
python -m venv venv

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

Create `backend/.env` using the variables in the [Environment Variables](#-environment-variables) section below, then start the FastAPI server:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000` (Swagger UI at `http://localhost:8000/docs`).

### 3. Frontend Setup

Open a second terminal from the repository root:

```bash
cd frontend
npm install
```

Create `frontend/.env.local`:

```env
VITE_API_BASE_URL=http://localhost:8000/api
```

Start the Vite dev server:

```bash
npm run dev
```

Open `http://localhost:5173` in your browser and confirm the top-right badge turns green (**`LANGGRAPH READY`**).

---

## 🔐 Environment Variables

### Backend (`backend/.env` or Hugging Face Space Secrets/Variables)

| Variable | Type | Example / Default | Description |
| :--- | :--- | :--- | :--- |
| `GROQ_API_KEY` | Secret | `gsk_...` | Primary Groq API key for fast inference |
| `GEMINI_API_KEY` | Secret | `AIza...` | Backup Google Gemini API key |
| `SECRET_KEY` | Secret | `32+ char random string` | Cryptographic signing key (`secrets.token_urlsafe(32)`) |
| `LLM_PROVIDER` | Variable | `groq` | Primary LLM provider (`groq` or `gemini`) |
| `LLM_MODEL` | Variable | `openai/gpt-oss-120b` | Primary chat/reasoning model |
| `LLM_FALLBACK_MODEL` | Variable | `openai/gpt-oss-20b` | Secondary fallback model (keep distinct from `LLM_MODEL`) |
| `QA_ECONOMY_MODE` | Variable | `true` | Reduces redundant LLM calls per query for lower latency |
| `TESSERACT_CMD` | Variable | `/usr/bin/tesseract` | Path to Tesseract executable (Windows: `C:\Program Files\Tesseract-OCR\tesseract.exe`) |
| `EMBEDDING_DEVICE` | Variable | `cpu` | Device for `BAAI/bge-m3` embeddings (`cpu` or `cuda`) |
| `ALLOWED_ORIGINS` | Variable | `https://nyaya-setu-ruby.vercel.app,http://localhost:5173` | Comma-separated CORS origins (no trailing slashes) |

### Frontend (`frontend/.env.local` or Vercel Config Variable)

| Variable | Type | Example | Description |
| :--- | :--- | :--- | :--- |
| `VITE_API_BASE_URL` | Config (Public) | `https://dattaraj14-nyayasetu-api.hf.space/api` | Base URL of the FastAPI `/api` prefix (no trailing slash) |

---

## 🚀 Production Deployment Overview

1. **Backend (Hugging Face Spaces):**
   * Deployed as a public **Gradio SDK (ZeroGPU)** Space wrapping the FastAPI app via `space_app.py` (`gr.mount_gradio_app`) on port `7860`.
   * System OCR dependencies (`tesseract-ocr`, `tesseract-ocr-hin`, `tesseract-ocr-mar`, `poppler-utils`, `libgl1`, `libglib2.0-0`) are installed via `packages.txt`.
   * Secrets and runtime variables are configured under **Space Settings → Variables and secrets**.
2. **Frontend (Vercel):**
   * Imported directly from this repository with **Root Directory** set to `frontend` and **Framework Preset** set to `Vite`.
   * `VITE_API_BASE_URL` is configured as a **Config** environment variable pointing to the public Space `/api` endpoint.

---

## 👤 Author

**Dattaraj Jakate** — [@Dattaraj14](https://github.com/Dattaraj14)
