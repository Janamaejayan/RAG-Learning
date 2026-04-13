import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Import from our newly created modular package
from modular import (
    process_all_pdfs,
    split_documents,
    EmbeddingManager,
    VectorStore,
    RAGRetriever,
    AdvancedRAGPipeline
)

def main():
    print("--- RAG Pipeline Initialization ---")
    
    # 1. Initialize core components
    # Using all-MiniLM-L6-v2 by default
    embedding_manager = EmbeddingManager()
    
    # Point the persist directory to data/vector_store
    vectorstore = VectorStore(persist_directory="data/vector_store")
    
    # ---------------------------------------------------------
    # OPTIONAL INGESTION PHASE 
    # Uncomment the following block to load and embed new PDFs
    # ---------------------------------------------------------
    """
    print("\n--- Document Ingestion Phase ---")
    all_pdf_docs = process_all_pdfs("data") # Your PDFs directory
    if all_pdf_docs:
        chunks = split_documents(all_pdf_docs)
        texts = [doc.page_content for doc in chunks]
        embeddings = embedding_manager.generate_embeddings(texts)
        vectorstore.add_documents(chunks, embeddings)
    """

    # 2. Setup the Retriever mechanism
    retriever = RAGRetriever(vector_store=vectorstore, embedding_manager=embedding_manager)

    # 3. Initialize Language Model
    load_dotenv()
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        print("\n[!] Error: GROQ_API_KEY not found in .env file.")
        print("Please make sure you have a .env file with your GROQ_API_KEY set.")
        return

    print("\nInitializing Language Model...")
    llm = ChatGroq(
        groq_api_key=groq_api_key, 
        model_name="llama-3.1-8b-instant", 
        temperature=0.1, 
        max_tokens=1024
    )

    # 4. Setup an Advanced Pipeline Pipeline
    adv_rag = AdvancedRAGPipeline(retriever=retriever, llm=llm)
    
    # 5. Execute an Example Query
    print("\n--- Execution Phase ---")
    query = "Explain what the students will learn from the principle of machine learning course?"
    print(f"Question: {query}\n")
    
    # We use stream=True to show real-time "thinking" feedback
    result = adv_rag.query(
        question=query, 
        top_k=3, 
        min_score=0.1, 
        stream=True, 
        summarize=True
    )

    print("\n" + "="*50)
    print("FINAL ANSWER:\n", result['answer'])
    if result.get('summary'):
        print("\nSUMMARY:\n", result['summary'])
    print("="*50)

if __name__ == "__main__":
    main()
