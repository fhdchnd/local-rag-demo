# Local RAG Demo

A small retrieval-augmented generation pipeline that runs entirely locally, no paid API required.

- **Ingest** (`ingest.py`): loads PDFs from `./knowledge_base`, chunks them (LangChain `RecursiveCharacterTextSplitter`), embeds locally (`sentence-transformers/all-MiniLM-L6-v2`), and persists a Chroma vector store.
- **Query** (`query.py`): retrieves the top-k relevant chunks for a question and answers strictly from that context (a local Ollama model, `llama3.2:3b`) - the prompt explicitly instructs the model to say when the context doesn't cover something rather than guess.

## Run it

```bash
pip install -r requirements.txt
ollama pull llama3.2:3b   # requires Ollama running locally
mkdir -p knowledge_base    # drop your own PDFs in here
python ingest.py
python query.py "your question here"
```

## Docker

```bash
docker build -t rag-demo .
docker run --rm -e OLLAMA_HOST=http://host.docker.internal:11434 rag-demo
```

Requires a reachable Ollama instance - not bundled in the image, since the model weights are large and the point of this demo is showing the retrieval/orchestration layer, not shipping an LLM in a container.

## Stack

LangChain 0.3.7 · ChromaDB · HuggingFace sentence-transformers (local embeddings) · Ollama (local inference) · PyPDF

## Why this exists

A minimal, honest example of RAG architecture: chunking strategy, local embeddings, a retriever, a strict-context prompt, and a CLI for asking questions - built to understand the pattern end to end, not a wrapper around someone else's tutorial.
