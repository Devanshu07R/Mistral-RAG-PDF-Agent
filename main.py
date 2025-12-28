from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

# 1. Load PDF
loader = PyPDFLoader("data/Agentic_AI_Synopsis Devanshu Dasgupta.pdf")
documents = loader.load()
print(f"Loaded {len(documents)} document(s)")

# 2. Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)
chunks = text_splitter.split_documents(documents)
print(f"Total Chunks Created: {len(chunks)}")

# 3. Create embeddings
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
print("Embeddings model loaded")

# 4. Create vector store
vector_store = FAISS.from_documents(chunks, embedding_model)
print("Vector store created")

# 5. Load local LLM via Ollama (STABLE)
llm = Ollama(model="mistral")
print("Mistral (Ollama) loaded")

# 6. Create RAG chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vector_store.as_retriever(search_kwargs={"k": 2}),
    chain_type="stuff",
    return_source_documents=True
)

print("\n🔥 RAG system ready! Ask questions from your PDF.\n")

# 7. Query loop
while True:
    query = input("Enter your question (or 'exit' to quit): ")
    if query.lower() == "exit":
        break

    response = qa_chain.invoke({"query": query})

    print("\nAnswer:\n", response["result"])
    print("\nSources:")
    for doc in response["source_documents"]:
        print("-", doc.metadata.get("page", "N/A"))
