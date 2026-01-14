# CrediTrust RAG-Powered Chatbot

## Setup
1. Clone the repo
2. Run `pip install -r requirements.txt`
3. Add `HUGGINGFACEHUB_API_TOKEN` to a `.env` file.
4. Place `complaints.csv` in `data/raw/`.

## Architecture
- **src/dataloader.py**: Cleans and filters CFPB data.
- **src/vector_engine.py**: Handles embeddings (all-MiniLM-L6-v2) and FAISS.
- **src/rag_app.py**: Orchestrates the RAG pipeline using Mistral-7B.
- **app.py**: Gradio interface for internal stakeholders.