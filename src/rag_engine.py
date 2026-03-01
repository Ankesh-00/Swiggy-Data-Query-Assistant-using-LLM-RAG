from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
import os

def get_rag_chain(vector_store, provider="openai", model_name="gpt-4o", api_key=None):
    """
    Creates a RetrievalQA chain with a specific LLM provider and model.
    """
    # Initialize the LLM based on provider
    if provider == "openai":
        llm = ChatOpenAI(model_name=model_name, temperature=0, openai_api_key=api_key)
    elif provider == "gemini":
        # Gemini often requires specific versioning or prefixes
        try:
            llm = ChatGoogleGenerativeAI(
                model=model_name, 
                google_api_key=api_key, 
                temperature=0,
                convert_system_message_to_human=True
            )
        except Exception as e:
            # Fallback to a very safe model name if the requested one fails during init
            llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=api_key, temperature=0)
    elif provider == "groq":
        llm = ChatGroq(model_name=model_name, groq_api_key=api_key, temperature=0)
    else:
        raise ValueError(f"Unsupported provider: {provider}")
    
    template = """
    You are a professional financial analyst. Use the following pieces of context from the Swiggy Annual Report to answer the user's question. 
    
    Rules:
    1. If the answer is not in the context, say "I'm sorry, but this specific information is not mentioned in the Swiggy Annual Report."
    2. Do NOT use outside knowledge. 
    3. Keep your response professional, structured, and strictly grounded in the text.
    
    Context:
    {context}
    
    Question: {question}
    
    Helpful Answer:"""
    
    QA_CHAIN_PROMPT = PromptTemplate(
        input_variables=["context", "question"],
        template=template,
    )
    
    qa_chain = RetrievalQA.from_chain_type(
        llm,
        retriever=vector_store.as_retriever(search_kwargs={"k": 5}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": QA_CHAIN_PROMPT}
    )
    
    return qa_chain

def answer_query(qa_chain, query):
    """
    Runs the query against the RAG chain with deep error trapping.
    """
    try:
        result = qa_chain.invoke({"query": query})
        return {
            "status": "success",
            "answer": result["result"],
            "sources": result["source_documents"]
        }
    except Exception as e:
        error_msg = str(e).lower()
        friendly_error = "An error occurred while generating the answer."
        
        if "insufficient_quota" in error_msg or "quota" in error_msg:
            friendly_error = "❌ **Quota Exceeded**: This API key has run out of credits. Please switch to a different provider in the sidebar (e.g., Groq or Gemini)."
        elif "404" in error_msg or "not_found" in error_msg:
            friendly_error = f"❌ **Model Not Found**: The model '{getattr(qa_chain.combine_documents_chain.llm_chain.llm, 'model_name', 'selected')}' is not available in your region. Try selecting a different model version in the sidebar."
        elif "api_key" in error_msg or "invalid" in error_msg:
            friendly_error = "❌ **Invalid API Key**: The key provided is incorrect. Please check the sidebar settings."
        elif "connection" in error_msg:
            friendly_error = "❌ **Connection Error**: Unstable internet or blocked connection. Try again or check your VPN/Firewall."
            
        return {
            "status": "error",
            "answer": friendly_error,
            "raw_error": str(e),
            "sources": []
        }
