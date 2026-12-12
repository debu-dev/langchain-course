import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_pinecone import PineconeVectorStore

import langchain.chat_models as chat_models
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ChatMessage, ToolMessage
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec
from langchain_ollama import OllamaEmbeddings

MODEL_GEMMA = "gemma4"
MODEL_ORNITH = "ornith"

load_dotenv()

if __name__ == "__main__":
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index_name = os.environ["INDEX_NAME"]

    if pc.has_index(index_name):
        print(f"Index {os.getenv('INDEX_NAME')} exists.")
        pc.delete_index(index_name)

    pc.create_index(name=index_name, vector_type= "dense", dimension=768, metric="cosine",spec=ServerlessSpec(cloud="aws", region="us-east-1"))
    print(f"Index {os.getenv('INDEX_NAME')} created.")

    loader = UnstructuredLoader(file_path="C:\\Users\\debur\\PycharmProjects\\langchain-course\\vectordb_medium.txt", chunking_strategy="basic", max_characters=100000)
    documents = loader.load()
    print(f"Loaded {len(documents)} documents from vectordb_medium.txt.")

    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    split_documents = text_splitter.split_documents(documents)
    print(f"Split into {len(split_documents)} chunks.")

    embeddings = OllamaEmbeddings(model="embeddinggemma-2", dimensions=768)
    PineconeVectorStore.from_documents(split_documents, embeddings, index_name=index_name)

    index = pc.Index(index_name)
    index_stats = index.describe_index_stats()
    print(f"Inserted {len(split_documents)} documents into Pinecone index stats {index_stats}")

