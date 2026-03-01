import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_and_process_pdf(pdf_path):
    """
    Loads a PDF and splits it into chunks.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found at {pdf_path}")
    
    # Load PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    
    # Text splitting
    # chunk_size and chunk_overlap are tuned for balanced context
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len,
        add_start_index=True,
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"Loaded {len(documents)} pages and split into {len(chunks)} chunks.")
    
    return chunks

if __name__ == "__main__":
    # Test loading
    pdf_path = os.path.join(os.path.dirname(__file__), "..", "data", "swiggy_annual_report.pdf")
    try:
        chunks = load_and_process_pdf(pdf_path)
    except Exception as e:
        print(f"Error: {e}")
