from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama

#Index = "Index/faiss_index" 
embedding = OllamaEmbeddings(model="llama3.2", 
                             base_url="http://localhost:11434")

db=FAISS.load_local (
    "Index/faiss_index",
    embedding,
    allow_dangerous_deserialization=True
)
retriever = db.as_retriever()

llm=ChatOllama (
    model= "llama3.2:latest",
    base_url="http://localhost:11434",
    temperature=0
)

while True:
  question = input("\nEquity Research for Mega Stock of US:")
  
#  if question == "exit":
#    break
  docs = retriever.get_relevant_documents (question)
  context = "\n".join([doc.page_content for doc in docs])
  prompt = f"""
  Answer based only on the context
  Context:{context} 
  Question:{question}
  """

  response = llm.invoke(prompt)
  print(f"\nAnswer: {response.content}")

