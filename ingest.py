"""Load the septic knowledge-base PDFs, chunk them, embed locally, persist to Chroma."""
import glob

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

KB_DIR = "./knowledge_base"
PERSIST_DIR = "chroma_db"

def main():
    pdf_paths = sorted(glob.glob(f"{KB_DIR}/*.pdf"))
    if not pdf_paths:
        raise SystemExit(f"no PDFs found in {KB_DIR}")

    docs = []
    for path in pdf_paths:
        docs.extend(PyPDFLoader(path).load())
    print(f"loaded {len(docs)} pages from {len(pdf_paths)} PDFs")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    print(f"split into {len(chunks)} chunks")

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    Chroma.from_documents(chunks, embeddings, persist_directory=PERSIST_DIR)
    print(f"persisted vector store to {PERSIST_DIR}")

if __name__ == "__main__":
    main()
