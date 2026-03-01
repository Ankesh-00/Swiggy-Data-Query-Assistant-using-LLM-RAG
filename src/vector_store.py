import os
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

def get_embeddings(model_type="openai", api_key=None):
    """
    Returns the embedding model based on selection.
    """
    if model_type == "openai":
        return OpenAIEmbeddings(openai_api_key=api_key)
    else:
        # High-performance local embedding model
        print("Loading local HuggingFace embeddings (all-MiniLM-L6-v2)...")
        return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def create_vector_store(chunks, model_type="openai", store_path="faiss_index", api_key=None):
    """
    Generates embeddings and stores them in FAISS vector database.
    """
    embeddings = get_embeddings(model_type, api_key=api_key)
    vector_store = FAISS.from_documents(chunks, embeddings)
    
    # Save locally
    store_full_path = f"{store_path}_{model_type}"
    vector_store.save_local(store_full_path)
    print(f"Vector store saved to {store_full_path}")
    
    return vector_store

def load_vector_store(model_type="openai", store_path="faiss_index", api_key=None):
    """
    Loads an existing FAISS vector store.
    """
    store_full_path = f"{store_path}_{model_type}"
    if not os.path.exists(store_full_path):
        return None
    
    embeddings = get_embeddings(model_type, api_key=api_key)
    return FAISS.load_local(store_full_path, embeddings, allow_dangerous_deserialization=True)
