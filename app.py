import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
import os

# --- Page configuration ---
st.set_page_config(
    page_title="Agentic AI Research Assistant",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# --- App Header ---
st.markdown("""
    <h1 style='text-align: center; color: #4B0082;'>🤖 Agentic RAG AI Research Assistant</h1>
    <p style='text-align: center; font-size:16px; color: gray;'>Upload a PDF and chat with it. Powered by Mistral & LangChain.</p>
""", unsafe_allow_html=True)

# --- Upload PDF ---
uploaded_file = st.file_uploader("📄 Upload your PDF", type="pdf", label_visibility="visible", help="Choose a PDF file to analyze")

if uploaded_file:
    pdf_path = os.path.join("data", uploaded_file.name)
    os.makedirs("data", exist_ok=True)
    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success(f"✅ PDF '{uploaded_file.name}' uploaded successfully!")

    # --- Load PDF ---
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    st.info(f"Loaded {len(documents)} document(s)")

    # --- Split into chunks ---
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(documents)
    st.info(f"Total Chunks Created: {len(chunks)}")

    # --- Create embeddings ---
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    st.info("Embeddings model loaded")

    # --- Create vector store ---
    vector_store = FAISS.from_documents(chunks, embedding_model)
    st.info("Vector store created")

    # --- Load local LLM via Ollama ---
    llm = Ollama(model="mistral")
    st.success("Mistral (Ollama) loaded")

    # --- Create RAG chain ---
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vector_store.as_retriever(search_kwargs={"k": 2}),
        chain_type="stuff",
        return_source_documents=True
    )

    # --- Initialize chat history ---
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # --- Query input ---
    user_query = st.text_input("Ask a question about your PDF:", placeholder="Type your question here and press Enter")

    if user_query:
        with st.spinner("🔎 Generating answer..."):
            response = qa_chain.invoke({"query": user_query})

        # Store conversation
        st.session_state.chat_history.append({"user": user_query, "ai": response})

    # --- Display chat ---
    st.markdown("---")
    st.markdown("<h3 style='text-align:center;'>💬 Chat History</h3>", unsafe_allow_html=True)
    for chat in st.session_state.chat_history:
        # User question
        st.markdown(f"<div style='text-align: right; background-color:#D8F3DC; padding:10px; border-radius:10px; margin:5px;'>"
                    f"<strong>You:</strong> {chat['user']}</div>", unsafe_allow_html=True)
        # AI answer
        st.markdown(f"<div style='text-align: left; background-color:#F1F0F0; padding:10px; border-radius:10px; margin:5px;'>"
                    f"<strong>AI:</strong> {chat['ai']['result']}<br>"
                    f"<em>Sources: {[doc.metadata.get('page', 'N/A') for doc in chat['ai']['source_documents']]}</em></div>", unsafe_allow_html=True)

st.markdown("<br><br><p style='text-align:center; color:gray;'>Made with ❤️ by Devanshu Dasgupta</p>", unsafe_allow_html=True)
