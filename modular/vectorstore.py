import os
import uuid
import chromadb
from typing import Any, List
import numpy as np

class VectorStore:
    def __init__(self, collection_name: str = "pdf_documents", persist_directory: str = "../data/vector_store"):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None
        self._init_store()

    def _init_store(self):
        try:
            os.makedirs(self.persist_directory, exist_ok=True)
            self.client = chromadb.PersistentClient(path=self.persist_directory)

            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "PDF document embeddings for RAG"}
            )

            print(f"Vector Store Initialized. Collection : {self.collection_name}")
            print(f'Existing documents in collection: {self.collection.count()}')

        except Exception as e:
            print(f"Error Initializing vector store : {e}")
            raise

    def add_documents(self, documents: List[Any], embeddings: np.ndarray):
        print(f"Adding {len(documents)} documents to vector Store..")

        ids = []
        metadatas = []
        document_text = []
        embeddings_list = []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            doc_id = f"doc_{uuid.uuid4().hex[:8]}_{i}"
            ids.append(doc_id)

            metadata = dict(doc.metadata)
            metadata['doc_index'] = i
            metadata['content_length'] = len(doc.page_content)
            metadatas.append(metadata)

            document_text.append(doc.page_content)
            embeddings_list.append(embedding.tolist())

            try:
                self.collection.add(
                    ids=ids,
                    embeddings=embeddings_list,
                    metadatas=metadatas,
                    documents=document_text
                )

                print(f"Successfully added {len(documents)} documents to vector store")
                print(f"Total documents in collection : {self.collection.count()}")
            
            except Exception as e:
                print(f"Error adding to vector store: {e}")
                raise
