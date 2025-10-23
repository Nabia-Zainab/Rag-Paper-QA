import os, glob
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()
PAPERS_DIR = "data/papers"
INDEX_DIR = "data/faiss_index"

def load_all_pdfs():
    docs = []
    for path in glob.glob(os.path.join(PAPERS_DIR, "*.pdf")):
        loader = PyPDFLoader(path)
        pdf_docs = loader.load()
        for d in pdf_docs:
            d.metadata["source"] = os.path.basename(path)
        docs.extend(pdf_docs)
    return docs

def main():
    raw_docs = load_all_pdfs()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
    chunks = splitter.split_documents(raw_docs)
    embeddings = OpenAIEmbeddings()
    vs = FAISS.from_documents(chunks, embeddings)
    os.makedirs(INDEX_DIR, exist_ok=True)
    vs.save_local(INDEX_DIR)
    print(f"Indexed {len(chunks)} chunks into {INDEX_DIR}")

if __name__ == "__main__":
    main()
