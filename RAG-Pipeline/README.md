# RAG Pipeline From Scratch

A complete Retrieval-Augmented Generation (RAG) pipeline based on [Krish Naik's RAG Tutorial](https://www.youtube.com/watch?v=MykcjWPJ6T4).

## Features

- **Multi-format Document Loading**: Supports PDF, TXT, CSV, Excel, Word, and JSON files
- **Text Chunking**: Uses RecursiveCharacterTextSplitter for intelligent document chunking
- **Embeddings**: Uses SentenceTransformers (all-MiniLM-L6-v2) for generating embeddings
- **Vector Store**: FAISS for efficient similarity search
- **LLM Integration**: Groq API with Gemma2-9b-it model for response generation

## Project Structure

```
RAG_Projects/
├── app.py                 # Main application entry point
├── requirements.txt       # Python dependencies
├── .env.example          # Environment variables template
├── data/                 # Place your documents here
├── faiss_store/          # Vector store persistence (auto-generated)
└── src/
    ├── __init__.py
    ├── data_loader.py    # Document loading utilities
    ├── embedding.py      # Text chunking and embedding pipeline
    ├── vectorstore.py    # FAISS vector store operations
    └── search.py         # RAG search with LLM summarization
```

## Setup

### 1. Create Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API Key

Copy `.env.example` to `.env` and add your Groq API key:

```bash
copy .env.example .env
```

Get your free API key from [Groq Console](https://console.groq.com/).

### 4. Add Documents

Place your documents (PDF, TXT, CSV, DOCX, XLSX, JSON) in the `data/` folder.

### 5. Build Vector Store and Run

```python
from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch

# Load and index documents
docs = load_all_documents("data")
store = FaissVectorStore("faiss_store")
store.build_from_documents(docs)

# Query the RAG system
rag_search = RAGSearch()
query = "Your question here"
summary = rag_search.search_and_summarize(query, top_k=3)
print(summary)
```

## Pipeline Components

### 1. Data Ingestion (`src/data_loader.py`)
Loads documents from multiple file formats using LangChain document loaders.

### 2. Embedding Pipeline (`src/embedding.py`)
- Chunks documents using RecursiveCharacterTextSplitter
- Generates embeddings using SentenceTransformers

### 3. Vector Store (`src/vectorstore.py`)
- Stores embeddings in FAISS index
- Supports persistence (save/load)
- Provides similarity search

### 4. RAG Search (`src/search.py`)
- Retrieves relevant chunks based on query
- Uses Groq LLM to generate summarized responses

## License

GPL-3.0

## Credits

Based on [Krish Naik's RAG Tutorials](https://github.com/krishnaik06/RAG-Tutorials)
