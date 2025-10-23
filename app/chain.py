import os
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

def build_retriever(index_dir: str, k: int = 5):
    embeddings = OpenAIEmbeddings()
    vs = FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)
    return vs.as_retriever(search_kwargs={"k": k})

def build_qa_chain(retriever):
    prompt_tmpl = """
    You are a precise academic assistant. Answer the user's query using the provided context.
    If the context is insufficient, say you are uncertain and suggest what information is missing.
    Always provide 1–3 bullet citations with source title and page.

    Query: {query}
    Context:
    {context}

    Answer:
    """
    prompt = PromptTemplate(template=prompt_tmpl, input_variables=["query","context"])
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )
    return chain
