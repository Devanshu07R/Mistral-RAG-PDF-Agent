from core.document_loader import load_pdf
from core.text_splitter import split_documents
from core.embeddings import get_embeddings_model
from core.vector_store import create_vector_store

# load and split
docs = load_pdf("data/Agentic_AI_Synopsis Devanshu Dasgupta.pdf")
chunks = split_documents(docs)

#embeddings
embedding_model = get_embeddings_model()

#Vector store
vector_store = create_vector_store(chunks, embedding_model)

#Test search
query = "What is Agentic AI?"
results = vector_store.similarity_search(query, k=2)

for i,doc in enumerate(results, 1):
    print(f"\nResult {i}")
    print(doc.page_content[:300])#
