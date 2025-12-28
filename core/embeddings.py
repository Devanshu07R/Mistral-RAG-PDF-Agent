from langchain_community.embeddings import HuggingFaceEmbeddings
from config.settings import EMBEDDING_MODEL

def get_embeddings_model():
    
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )
    
    return embeddings


# embeddings basically converts the meaning into the numbers
# semantic analysis becomes possible
# this is basically how Perplexity / Chatgpt retrieval works#