from langchain_community.document_loaders import PyPDFLoader
loader= PyPDFLoader(r"C:\Users\HP\Desktop\The Hedge Knight I - George R. R. Martin.pdf")
documents= loader.load()
#print(len(documents))
#print(documents[5].page_content)

from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter= RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks= splitter.split_documents(documents)
#print(len(chunks))

from langchain_huggingface import HuggingFaceEmbeddings

embedding_model= HuggingFaceEmbeddings(model_name= "sentence-transformers/all-MiniLM-L6-v2")

from langchain_community.vectorstores import FAISS

vectorstore= FAISS.from_documents(chunks, embedding_model)
vectorstore.save_local("faiss_index")
