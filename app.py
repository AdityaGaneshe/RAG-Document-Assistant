import streamlit as st

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

# Page config
st.set_page_config(page_title="RAG Document Assistant", layout="wide")

st.title("📄 RAG-Powered Document Assistant")
st.write("Ask questions based on the uploaded PDF documents.")

# Load embeddings (same as ingest.py)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load ChromaDB
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

# Retriever
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)

# LLM (LLaMA-3 via Ollama)
llm = Ollama(model="llama3")

# RAG Chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)

# User input
query = st.text_input("🔍 Enter your question:")

if query:
    with st.spinner("Thinking..."):
        response = qa_chain(query)

    st.subheader("✅ Answer")
    st.write(response["result"])

    # Optional: show sources
    with st.expander("📌 Source Chunks"):
        for i, doc in enumerate(response["source_documents"]):
            st.markdown(f"**Source {i+1}:**")
            st.write(doc.page_content[:500])
