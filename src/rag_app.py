# src/rag_app.py
from langchain_core.prompts import PromptTemplate       # Updated import
from langchain.chains import RetrievalQA
from langchain_community.llms import HuggingFaceHub
# If you get an error with RetrievalQA, use: 
# from langchain.chains.retrieval_qa.base import RetrievalQA

class ComplaintRAG:
    def __init__(self, vector_store, hf_api_token=None):
        self.vector_store = vector_store
        
        # Ensure token is provided
        if not hf_api_token:
            import os
            hf_api_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

        self.llm = HuggingFaceHub(
            repo_id="mistralai/Mistral-7B-Instruct-v0.2",
            huggingfacehub_api_token=hf_api_token,
            model_kwargs={"temperature": 0.1, "max_new_tokens": 512}
        )

        self.template = """
        You are a financial analyst assistant for CrediTrust. Your task is to answer questions about customer complaints. 
        Use the following retrieved complaint excerpts to formulate your answer. 
        If the context doesn't contain the answer, state that you don't have enough information.

        Context: {context}

        Question: {question}

        Answer:"""

        self.prompt = PromptTemplate(
            template=self.template, 
            input_variables=["context", "question"]
        )

    def get_response(self, query):
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vector_store.as_retriever(search_kwargs={"k": 5}),
            return_source_documents=True,
            chain_type_kwargs={"prompt": self.prompt}
        )
        return qa_chain.invoke({"query": query})