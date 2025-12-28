#Cental configuration for the RAG systems....

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

#Embeddings
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

#LLM
LLM_MODEL = "mistral"

#Vector
VECTOR_DB_PATH = "faiss_index"

#retrieval
TOP_K = 3