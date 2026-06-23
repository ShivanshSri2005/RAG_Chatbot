from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

embedding_model= HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore= FAISS.load_local("faiss_index", embedding_model, allow_dangerous_deserialization=True)

query= input("Ask a question: ")
docs= vectorstore.similarity_search(query, k=3)
#print(docs)
context= "\n\n".join(
    [doc.page_content for doc in docs]
)

prompt= f"""
Answer only from the context provided.
Context:
{context}

Question:
{query}"""

print(prompt)
#from openai import OpenAI
from groq import Groq

client= Groq(api_key="GROQ_API_key")  
response= client.chat.completions.create(model="llama-3.3-70b-versatile", 
                                         messages=[{"role": "user", "content":prompt}])
print(response.choices[0].message.content)