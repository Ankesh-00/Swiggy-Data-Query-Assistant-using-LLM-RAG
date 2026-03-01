import streamlit as st
import os
from dotenv import load_dotenv
from processor import load_and_process_pdf
from vector_store import create_vector_store, load_vector_store
from rag_engine import get_rag_chain, answer_query

# Page config
st.set_page_config(page_title="Swiggy Insight Pro", page_icon="🧡", layout="wide")

# Enhanced Orange Theme
st.markdown("""
    <style>
    .main { background-color: #fcfcfc; }
    .stButton>button { background-color: #fc8019; color: white; border-radius: 8px; font-weight: bold; width: 100%; border: none; }
    .stButton>button:hover { background-color: #e67316; }
    .header-text { color: #fc8019; font-size: 2.8rem; font-weight: 800; margin-bottom: 0px; }
    .status-box { padding: 10px; border-radius: 5px; background: #fff; border-left: 5px solid #fc8019; margin: 10px 0; font-size: 0.9rem; }
    .sidebar .stSelectbox label { color: #3d4152; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True)

load_dotenv()

def main():
    # Sidebar
    with st.sidebar:
        st.image("https://upload.wikimedia.org/wikipedia/en/thumb/1/12/Swiggy_logo.svg/1200px-Swiggy_logo.svg.png", width=120)
        st.markdown("### 🛠️ AI Configuration")
        
        provider = st.selectbox(
            "Select LLM Vendor",
            options=["Groq (Fastest/Free)", "Google Gemini (Free Tier)", "OpenAI (Premium)"]
        )
        
        # Dynamic Model Selection based on Provider
        if "Groq" in provider:
            provider_type = "groq"
            model_name = st.selectbox("Model Version", ["llama-3.3-70b-versatile", "mixtral-8x7b-32768", "llama-3.1-8b-instant"])
            api_label = "Groq API Key"
            key_link = "https://console.groq.com/keys"
        elif "Gemini" in provider:
            provider_type = "gemini"
            model_name = st.selectbox("Model Version", ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-1.0-pro"])
            api_label = "Gemini API Key"
            key_link = "https://aistudio.google.com/app/apikey"
        else:
            provider_type = "openai"
            model_name = "gpt-4o"
            api_label = "OpenAI API Key"
            key_link = "https://platform.openai.com/api-keys"

        api_key = st.text_input(api_label, type="password")
        if api_key:
            st.success(f"✅ {provider} Connected")
            st.caption(f"[Get your key here]({key_link})")
        else:
            st.warning(f"Enter your {api_label}")

        st.markdown("---")
        st.markdown("### 🧠 Memory Engine")
        emb_option = st.selectbox("Embedding Search", ["Local MiniLM (Free/Offline)", "OpenAI (Credits Required)"])
        emb_type = "local" if "Local" in emb_option else "openai"
        
        if st.button("🧪 Diagnostics"):
            import socket
            try:
                socket.create_connection(("8.8.8.8", 53), timeout=3)
                st.info("Network: Online")
            except: st.error("Network: Offline")

    # Main Body
    st.markdown('<p class="header-text">Swiggy Insight</p>', unsafe_allow_html=True)
    st.info("Intelligence platform for Swiggy Annual Report FY 2024-25")

    if not api_key:
        st.stop()

    # Resource Loading
    pdf_path = os.path.join(os.path.dirname(__file__), "..", "data", "swiggy_annual_report.pdf")
    
    # Initialize Engine
    engine_id = f"{emb_type}_{provider_type}_{model_name}"
    if 'current_engine' not in st.session_state or st.session_state.current_engine != engine_id:
        with st.spinner("🚀 Spinning up RAG Engine..."):
            try:
                store_base = os.path.join(os.path.dirname(__file__), "..", "faiss_index")
                vector_store = load_vector_store(emb_type, store_base, api_key=api_key if emb_type == "openai" else None)
                
                if not vector_store:
                    chunks = load_and_process_pdf(pdf_path)
                    vector_store = create_vector_store(chunks, emb_type, store_base, api_key=api_key if emb_type == "openai" else None)
                
                st.session_state.vector_store = vector_store
                st.session_state.qa_chain = get_rag_chain(vector_store, provider=provider_type, model_name=model_name, api_key=api_key)
                st.session_state.current_engine = engine_id
            except Exception as e:
                st.error(f"Engine Failure: {str(e)}")
                st.stop()

    # Chat
    if "messages" not in st.session_state: st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander("📚 Evidence from Report"):
                    for i, doc in enumerate(msg["sources"]):
                        st.markdown(f"**Chunk {i+1} (Page {doc.metadata.get('page', 0)+1}):**")
                        st.write(doc.page_content[:400] + "...")

    if prompt := st.chat_input("Ask a question about Swiggy..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"): st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Checking Swiggy Data..."):
                # Always get raw context first for transparency
                retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 5})
                raw_docs = retriever.invoke(prompt)
                
                response = answer_query(st.session_state.qa_chain, prompt)
                
                if response["status"] == "success":
                    st.markdown(response["answer"])
                    current_sources = response["sources"]
                else:
                    st.warning(response["answer"])
                    st.info("I found the following relevant data in the report, but couldn't summarize it:")
                    st.write(raw_docs[0].page_content[:500] + "...")
                    current_sources = raw_docs

                with st.expander("📚 Evidence from Report", expanded=(response["status"] == "error")):
                    for i, doc in enumerate(current_sources):
                        st.markdown(f"**Chunk {i+1} (Page {doc.metadata.get('page', 0)+1}):**")
                        st.write(doc.page_content[:400] + "...")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response["answer"],
                    "sources": current_sources
                })

if __name__ == "__main__":
    main()
