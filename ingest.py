import os
import pandas as pd
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

DATA_DIR = "data"
DB_DIR = "vector_store"

def load_documents():
    documents = []

    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(f"Directory '{DATA_DIR}' not found. Please create it and add data.")

    for file_name in os.listdir(DATA_DIR):
        file_path = os.path.join(DATA_DIR, file_name)

        # 1. Text files (.txt)
        if file_name.endswith(".txt"):
            loader = TextLoader(file_path, encoding="utf-8")
            loaded = loader.load()
            documents.extend(loaded)
            print(f" Loaded {len(loaded)} document(s) from {file_name}")

        # 2. PDF files (.pdf)
        elif file_name.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
            loaded = loader.load()
            documents.extend(loaded)
            print(f" Loaded {len(loaded)} page(s) from {file_name}")

        # 3. CSV files (.csv) - Handles both drug catalog and surgical packages
        elif file_name.endswith(".csv"):
            df = pd.read_csv(file_path)
            for _, row in df.iterrows():
                content = "\n".join([f"{col.replace('_', ' ')}: {val}" for col, val in row.items() if pd.notna(val)])
                documents.append(
                    Document(
                        page_content=content,
                        metadata={"source": file_name, "category": "Structured_Catalog"}
                    )
                )
            print(f" Loaded {len(df)} records from {file_name}")

    return documents

def run_ingestion():
    print("Reading data sources...")
    docs = load_documents()
    if not docs:
        print("No documents found to index.")
        return

    # Semantic Chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(docs)
    print(f"Total semantic chunks created: {len(chunks)}")

    # Load 120MB CPU embedding model
    print("Initializing embedding model (sentence-transformers/all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )

    print("Building persistent ChromaDB vector store...")
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )
    print(f" Ingestion complete! Vector database saved in '{DB_DIR}'.")

if __name__ == "__main__":
    run_ingestion()