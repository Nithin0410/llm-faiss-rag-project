# 🤖 Project Knowledge Assistant (RAG with FAISS & Streamlit)

A **Streamlit-based Retrieval-Augmented Generation (RAG) application** that enables users to ask natural-language questions or request structured metadata about a project.
The system uses **FAISS for semantic retrieval**, **LLMs for generation**, and **hybrid intent detection** to automatically route user queries — all through a **single input interface**.

---

## 🚀 What This Project Does

This application allows users to interact with project documentation and source code in a natural way.

Based on the user’s input, the system automatically:

- Generates structured project metadata when explicitly requested
- Answers project-related questions using context-aware RAG
- Returns fast, grounded responses using local vector search
- Avoids hallucinations by restricting LLM context to retrieved data

---

## 🧠 Key Features

- Retrieval-Augmented Generation (RAG) using FAISS
- Hybrid intent detection (rule-based + LLM-based)
- Semantic search over documentation and source code
- Optimized Streamlit performance using resource caching
- Clean, single-input user experience
- GPU-accelerated local inference (RTX supported)

---

## 🏗️ System Architecture

```
User Input
   ↓
Hybrid Intent Detection
(Rules + LLM)
   ↓
┌───────────────────────────────┐
│                               │
│  Metadata Generation (RAG)    │
│  OR                           │
│  Question Answering (RAG)     │
│                               │
└───────────────────────────────┘
           ↓
   FAISS Vector Retrieval
           ↓
        LLM
           ↓
   Clean Streamlit Output
```

---

## 🧰 Tech Stack

| Layer | Technology |
|------|-----------|
| Language | Python 3.10 |
| UI Framework | Streamlit |
| LLM | LLaMA (via Ollama) |
| RAG Framework | LangChain |
| Vector Database | FAISS |
| Embeddings | Sentence Transformers |
| Acceleration | NVIDIA CUDA (RTX) |
| Version Control | Git & GitHub |

---

## 📁 Project Structure

```
llm-faiss-metadata-project/
│
├── data/
│   ├── docs/        # Documentation (.pdf, .txt, .md)
│   └── code/        # Source code files
│
├── vector_store/    # FAISS index (generated)
│
├── app.py           # Streamlit UI
├── ingest.py        # Document Ingestion & FAISS creation
├── rag_pipeline.py  # RAG logic + intent detection
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Prerequisites

- Python 3.10
- NVIDIA GPU (RTX 3050+ recommended)
- NVIDIA drivers installed
- CUDA-enabled environment

Verify GPU:
```bash
nvidia-smi
```

---

## 🦙 Install Ollama (LLM Runtime)

Download and install:
https://ollama.com

Pull the model:
```bash
ollama pull llama3:8b
```

Test:
```bash
ollama run llama3:8b
```

---

## 🧪 Setup Instructions

### Clone Repository
```bash
git clone hhttps://github.com/Nithin0410/llm-faiss-metadata-project.git
cd llm-faiss-metadata-project
```

### Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Add Your Data

Place files in:
```
data/docs/   → PDFs / TXT documentation
data/code/   → Source code files (.py, .js, etc.)
```

### Generate FAISS Vector Store
```bash
python ingest.py
```

### Run Web App
```bash
streamlit run app.py
```

Open:
```
http://localhost:8501
```
---

## 💬 Example Queries

- Generate metadata for this project
- What technologies are used?
- How does the ingestion pipeline work?

---

## ⚡ Performance Optimizations

- Cached embeddings, FAISS index, and RAG chains
- Eliminated repeated model initialization
- Achieved sub-second semantic retrieval latency

---

## 📜 License

Open-source for educational and portfolio use.
