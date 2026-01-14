
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import pandas as pd

class VectorEngine:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.embeddings = HuggingFaceEmbeddings(model_name=model_name)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        self.vector_store = None

    def create_stratified_sample(self, df, n_samples=15000):
        # Ensure we have proportional representation
        return df.groupby('Product', group_keys=False).apply(
            lambda x: x.sample(min(len(x), n_samples // 4))
        )

    def build_index(self, df, text_column='cleaned_narrative'):
        documents = []
        metadatas = []

        for _, row in df.iterrows():
            chunks = self.text_splitter.split_text(row[text_column])
            for chunk in chunks:
                documents.append(chunk)
                metadatas.append({
                    "complaint_id": row.get('Complaint ID', 'N/A'),
                    "product": row['Product'],
                    "issue": row.get('Issue', 'N/A')
                })

        self.vector_store = FAISS.from_texts(
            texts=documents, 
            embedding=self.embeddings, 
            metadatas=metadatas
        )
        return self.vector_store

    def save_vector_store(self, path="vector_store/faiss_index"):
        self.vector_store.save_local(path)

    def load_vector_store(self, path="vector_store/faiss_index"):
        self.vector_store = FAISS.load_local(path, self.embeddings, allow_dangerous_deserialization=True)