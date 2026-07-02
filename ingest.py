#import langchain
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

file_path = "data/equity_research_matrix.pdf"

# ==========================================
# 1. READ & INGEST EQUITY RESEARCH PAPER
# ==========================================
#def ingest_pdf(file_path):
#    """Loads and splits the PDF document into manageable chunks."""
    
loader = PyPDFLoader(file_path)
documents = loader.load()
    
    # Financial data requires small chunks to keep numbers and context together
text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, 
        chunk_overlap=100
    )
docs = text_splitter.split_documents(documents)

embeddings = OllamaEmbeddings(
        model="llama3.2", 
        base_url="http://localhost:11434"   
    )
db = FAISS.from_documents(docs, embeddings)
db.save_local("Index/faiss_index")
print("Ingestion complete. FAISS index saved to 'Index/faiss_index'.")   
