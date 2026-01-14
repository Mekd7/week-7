# app.py
import gradio as gr
import os
from src.vector_engine import VectorEngine
from src.rag_app import ComplaintRAG
from dotenv import load_dotenv

load_dotenv()

# Initialize
engine = VectorEngine()
engine.load_vector_store("vector_store/faiss_index")
rag = ComplaintRAG(engine.vector_store, hf_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"))

def chat_interface(question):
    result = rag.get_response(question)
    answer = result['result']
    
    sources = "\n\n---\n**Sources:**\n"
    for doc in result['source_documents']:
        sources += f"- [Product: {doc.metadata['product']}] {doc.page_content[:200]}...\n"
    
    return answer + sources

demo = gr.Interface(
    fn=chat_interface,
    inputs=gr.Textbox(label="Ask about customer complaints"),
    outputs=gr.Markdown(label="Analysis"),
    title="CrediTrust Complaint Analyzer"
)

if __name__ == "__main__":
    demo.launch()