# Elora V2 — Multi-Model AI & Knowledge Assistant

**Codomax Digital Solutions | Generative AI Internship | Module 4 — RAG, Embeddings & Vector Databases**

Elora V2 extends the Module 3 chatbot into a multi-model AI and document knowledge assistant. It combines general conversations with retrieval-augmented generation (RAG), local sentence embeddings, session-isolated ChromaDB collections, and automatic model fallback. Its refined Modern Luxe interface uses an ivory, blush and burgundy palette.

## Features

- General chat with conversation history and optional custom response instructions.
- Automatic document chat when a conversation has attached files.
- PDF, DOCX and TXT document uploads (up to 10 MB per file).
- Text extraction, cleaning, overlapping 800-character chunks, and semantic retrieval.
- Document-specific question answering and overviews, with references grouped by document.
- Similarity threshold for specific questions and a clear response when no relevant context is found.
- Multi-model selection using OpenRouter and Groq, with fallback across configured providers.
- Recent chats, search, rename and delete, conversation-specific attachments, and an independently scrollable chat area.
- Separate in-memory document and conversation state for each browser session.

## Architecture

```mermaid
flowchart TD
    A[Gradio interface] --> B{Active chat has attachments?}
    B -- No --> C[General conversation and history]
    B -- Yes --> D[PDF / DOCX / TXT ingestion]
    D --> E[Clean and chunk text]
    E --> F[SentenceTransformer embeddings]
    F --> G[Session-specific ChromaDB]
    G --> H[Semantic retrieval or document overview]
    H --> I[Grounded context and source references]
    C --> J[Preferred model]
    I --> J
    J --> K{Provider responds?}
    K -- Yes --> L[Answer in Elora]
    K -- No --> M[Try another configured model]
    M --> K
```

The document vector index is created during the session, and subsequent questions query the existing index rather than reprocessing the file. The embedding model runs locally; only the selected model prompts and relevant text excerpts are sent to the configured AI provider.

## Technology stack

| Layer | Technology |
|---|---|
| Language | Python |
| Frontend | Gradio 6.33.1 and custom CSS |
| LLM APIs | OpenRouter (OpenAI-compatible SDK), Groq |
| Embeddings | Sentence Transformers: all-MiniLM-L6-v2 |
| Vector database | ChromaDB 1.5.9 (in-memory, session-specific collections) |
| Document extraction | pypdf, python-docx |
| Environment configuration | python-dotenv |

The default model registry preserves the five models from the notebook. Provider availability, model IDs, quotas and rate limits may change. If a requested model fails, Elora tries the configured fallback order. Both API keys are needed to exercise cross-provider fallback; either one alone is sufficient for that provider's models.

## Project structure

```text
mod 4/
├── app.py
├── elora_v2_final_ui.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── codomax_mod_4_public.ipynb
└── tests/
    └── test_elora.py
```

The public notebook is the original learning notebook with execution outputs and notebook metadata removed. It remains a Colab-oriented record of the practical exercises, not the application entry point. Some experimental cells depend on manual file uploads and earlier notebook state. The included `elora_v2_final_ui.py` is the supporting UI file for the notebook’s final Colab upload cell; it does not need to be run separately in VS Code. Use `app.py` for local execution.

## Run locally in VS Code (Windows)

**Use Python 3.12** for compatibility with the Gradio, vector-search and PyTorch-based embedding dependencies. If it is not installed, install Python 3.12 alongside your existing Python version. This avoids changing the interpreter used by your other projects.

1. Open the existing Codomax repository in VS Code.
2. Copy this package's files into your `mod 4` folder. Keep the Module 3 application unchanged.
3. Open the integrated PowerShell terminal at the repository root:

   ```powershell
   cd "mod 4"
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   Copy-Item .env.example .env
   ```

   Using the virtual environment's Python executable directly avoids requiring PowerShell activation scripts. Install only once per environment. If your terminal already starts inside `mod 4`, skip the first command.

4. Open the new `.env` file in VS Code and fill in your real keys. Do not add quotation marks unless your key format requires them.

   ```dotenv
   OPENROUTER_API_KEY=your_openrouter_key
   GROQ_API_KEY=your_groq_key
   ```

   At least one provider must have a valid key to generate answers. Never commit the populated `.env` or paste either key into a public notebook.

5. Start the app:

   ```powershell
   .\.venv\Scripts\python.exe app.py
   ```

   Elora starts on localhost (typically `http://127.0.0.1:7860`) and opens in your browser. Use the URL printed in the terminal if the port differs. Stop it with Ctrl+C.

The first document upload may take longer: the embedding model must be downloaded from Hugging Face if it is not cached yet. Later uploads use the loaded model. Package installation, the initial model download, and API requests need an internet connection.

### Offline integration checks

After installing dependencies, run:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

These tests use the real Gradio and ChromaDB libraries but deterministic test embeddings and simulated LLM responses, so they do not require downloading the transformer or calling a paid API. They check extraction of synthetic TXT/DOCX/PDF files, similarity retrieval, overview routing, source display, attachment and session isolation, graceful no-key behavior, model fallback, and the Gradio conversation event handlers.

Packaging validation: all six integration test cases passed on Python 3.12 with Gradio 6.33.1 and ChromaDB 1.5.9, and the local Gradio server returned HTTP 200. Windows installation, live provider responses, and the real embedding-model download were not tested in this environment.

For a live end-to-end check, provide your API keys, send a general message, attach a **non-sensitive** sample text document, ask a relevant question, open the references, and verify that a new chat does not inherit attachments. Test rename, delete and model switching. Real API access and model download depend on your own network and credentials.

## Privacy and limitations

- Elora runs locally by default; no public Gradio share link is created.
- Uploaded documents and chat messages are session data, not a permanent knowledge base. Closing, expiring or restarting the session can lose them.
- Removing an attachment from a chat limits that chat's retrieval. An indexed copy may still exist within that session for reuse.
- Text extracted from documents can be included in prompts to external providers, including an alternative provider if fallback is used. Do not attach confidential documents unless you are authorized to share them with those providers.
- Scanned PDFs without readable text need OCR before ingestion. DOCX extraction covers paragraphs, not all tables, images or embedded objects.
- Overview requests have a context limit; coverage can be partial in long documents.
- Similarity thresholds, context limits and LLM answers can be imperfect. Verify important information.

## GitHub submission

Keep the original Colab notebook backed up privately. For the public repository, review the output-cleared notebook, rename it to your preferred notebook filename, and **do not commit the original notebook if its outputs contain private document content, temporary links or personal information**. Verify source cells as well. Do not commit API keys, private documents, `.env`, downloaded model caches, or database backups.

Add screenshots using non-sensitive test data if needed. Review `git status` before committing. The root repository README can link to this Module 4 README; Module 3 stays intact.

## Author

Deepika B.R. — B.Tech Information Technology  
Generative AI Internship, Codomax Digital Solutions
