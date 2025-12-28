from core.document_loader import load_pdf
from core.text_splitter import split_documents

docs = load_pdf("data/Agentic_AI_Synopsis Devanshu Dasgupta.pdf")
chunks = split_documents(docs)

print(f"Documents: {len(docs)}")
print(f"Chunks: {len(chunks)}")
print(chunks[0].page_content[:200])
