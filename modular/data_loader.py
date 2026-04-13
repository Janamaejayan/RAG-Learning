import os
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def process_all_pdfs(pdf_directory):
    all_docs = []
    pdf_dir = Path(pdf_directory)

    pdf_files = list(pdf_dir.glob('**/*.pdf'))
    print(f"Found {len(pdf_files)} files to process")

    for pdf_file in pdf_files:
        print(f'Processing: {pdf_file.name}')
        try:
            loader = PyPDFLoader(str(pdf_file))
            documents = loader.load()

            for doc in documents:
                doc.metadata["source_file"] = pdf_file.name 
                doc.metadata['file_type'] = 'pdf'
            
            all_docs.extend(documents)
            print(f"Loaded {len(documents)} pages")
        
        except Exception as e:
            print(f"Error {e}")
    
    print(f"Total docs loaded {len(all_docs)}")
    return all_docs

def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )

    split_docs = text_splitter.split_documents(documents)
    print(f"Splitted {len(documents)} into {len(split_docs)} chunks")

    if(split_docs):
        print("\n Example Chunk")
        print(f'Content : {split_docs[0].page_content[:200]}...')
        print(f"MetaData : {split_docs[0].metadata}")

    return split_docs
