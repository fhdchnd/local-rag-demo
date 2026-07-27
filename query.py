"""Ask questions against the septic knowledge base via retrieval + a local Ollama model."""
import sys

from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings

PERSIST_DIR = "chroma_db"

PROMPT = ChatPromptTemplate.from_template(
    "Answer the question using only the context below. "
    "If the context doesn't cover it, say so, don't guess.\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)

def format_docs(docs):
    return "\n\n".join(f"[{d.metadata.get('source', '?')} p{d.metadata.get('page', '?')}] {d.page_content}" for d in docs)

def main():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    store = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
    retriever = store.as_retriever(search_kwargs={"k": 4})

    llm = ChatOllama(model="llama3.2:3b", temperature=0)
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )

    question = " ".join(sys.argv[1:]) or input("question: ")
    docs = retriever.invoke(question)
    print("\n--- retrieved chunks ---")
    for d in docs:
        print(f"  {d.metadata.get('source', '?')} p{d.metadata.get('page', '?')}")
    print("\n--- answer ---")
    print(chain.invoke(question))

if __name__ == "__main__":
    main()
