# Jarvis-like RAG Chatbot (Local LLaMA + Pinecone)

This project is a production-ready mini app that runs locally. It uses a self-hosted LLaMA model via Ollama, Pinecone for vector search, and Streamlit for a chat UI with conversation history.

## Folder Structure

```
.
├─ .github/
│  └─ copilot-instructions.md
├─ src/
│  ├─ app.py
│  ├─ ingest.py
│  └─ rag/
│     ├─ __init__.py
│     ├─ config.py
│     ├─ embeddings.py
│     ├─ ingestion.py
│     ├─ qa.py
│     └─ vectorstore.py
├─ .env.example
├─ .gitignore
├─ requirements.txt
└─ README.md
```

## Installation Steps

Python 3.12 is required. If you installed Python 3.13, use 3.12 for this project.

1) Create a virtual environment and install dependencies.

2) Install and start Ollama, then pull the models:
- Chat model: `llama3.1`
- Embeddings model: `nomic-embed-text`

3) Create a Pinecone index or let the app create one for you (serverless).

4) Copy `.env.example` to `.env` and fill in your Pinecone keys and settings.

## Example Usage

### Ingest Documents

Run:

`python src/ingest.py "./your-docs"`

Supported formats: PDF, TXT, DOCX.

### Start Chat UI

Run:

`streamlit run src/app.py`

Ask questions in the UI. The app retrieves relevant document chunks from Pinecone and answers using the local LLaMA model.

## Notes

- The Pinecone index is created automatically if it does not exist.
- Set `PINECONE_DIMENSION` to match the embedding model dimensions (nomic-embed-text is 768).
- Conversation history is stored in the Streamlit session.
