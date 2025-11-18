# AmbedkarGPT-Intern-Task

A simple command-line Retrieval-Augmented Generation (RAG) Q&A system over a short excerpt of Dr. B.R. Ambedkar's "Annihilation of Caste".

Tech stack:
- Python 3.8+
- LangChain
- ChromaDB (local, persistent vector store)
- HuggingFaceEmbeddings (sentence-transformers/all-MiniLM-L6-v2)
- Ollama (Mistral 7B) as the LLM (local, free)

## Files
- `main.py` — the CLI main program
- `speech.txt` — provided speech excerpt to index
- `requirements.txt` — Python dependencies
- `.gitignore`

## Setup (high-level)

1. Clone the repository
   git clone <your-repo-url>
   cd AmbedkarGPT-Intern-Task

2. Create & activate a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate        # Linux / macOS
   venv\Scripts\activate          # Windows

3. Install dependencies

   pip install --upgrade pip
   pip install -r requirements.txt

4. Install & run Ollama

   Download Ollama: https://ollama.ai/download
   Pull the Mistral model: ollama pull mistral

   Start Ollama (it usually runs automatically): ollama run mistral

5. Build the vector store
   python main.py --build

6. Ask a question : Examples

   python main.py --query "What is the real remedy to caste?"
   python main.py --query    "What is Ambedkar's stance on the sanctity of the shastras?"