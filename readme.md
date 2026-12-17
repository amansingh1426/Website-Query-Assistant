# Website Query Assistant

[![CI](https://github.com/amansingh1426/Website-Query-Assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/amansingh1426/Website-Query-Assistant/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Ask questions about one public HTML page. Supply a direct HTTPS address on port 443. Redirects, non-public destinations and pages over 2 MB are rejected. Only submit content you may share with the model provider.

```mermaid
flowchart TD
    HTTPS --> Loader
    Loader --> Chunks
    Chunks --> FAISS
    Question --> FAISS
    FAISS --> Gemini
    Gemini --> Streamlit
```

[Verification guide](docs/verification.md) · [Model card](docs/MODEL_CARD.md)


Website Query Assistant is a Streamlit-based Retrieval-Augmented Generation (RAG) app that lets you chat with any public webpage.

You provide a website URL, the app extracts and chunks the page content, builds embeddings with Google Gemini, stores vectors in FAISS, and answers questions grounded in that page.

## Key Features

- Website-to-chat workflow from a single URL input
- RAG pipeline using LangChain + FAISS
- Gemini embeddings with `models/gemini-embedding-001`
- Conversational Q&A over page context
- Chat model fallback support for better reliability
- Friendly in-app error messages for common quota/model issues

## Tech Stack

- Python 3.12
- Streamlit
- LangChain
- Google Gemini API (`langchain-google-genai` + `google-generativeai`)
- FAISS (`faiss-cpu`)
- BeautifulSoup4

## Project Structure

```text
Website Query Assistant/
|-- src/
|   |-- app.py
|-- docs/
|   |-- HTML-rag-diagram.jpg
|-- requirements.txt
|-- readme.md
|-- .env  (local, not committed)
```

## How It Works

1. Load webpage content using the restricted HTTPS loader
2. Split content into chunks with `RecursiveCharacterTextSplitter`
3. Generate embeddings using Gemini embedding model
4. Store vectors in FAISS
5. Retrieve relevant chunks for each user query
6. Generate a grounded answer with Gemini chat model

## Setup

Use Python 3.12 with the included constraints.

1. Clone the repository

```bash
git clone https://github.com/amansingh1426/Website-Query-Assistant.git
cd Website-Query-Assistant
```

2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_gemini_api_key
GEMINI_CHAT_MODEL=models/gemini-2.5-flash
```

Notes:

- `GOOGLE_API_KEY` is required.
- `GEMINI_CHAT_MODEL` is optional. If omitted, the app uses internal fallback models.
- Use full model names (for example `models/gemini-2.5-flash`).

## Run the App

```bash
streamlit run src/app.py
```

Then open the local URL shown in your terminal (usually `http://localhost:8501`).

## Usage

1. Enter a website URL in the sidebar
2. Wait for website processing to complete
3. Ask questions in the chat input
4. Review grounded responses based on the loaded page

If you switch to a new URL, the app resets context and rebuilds the vector store for that page.

## Troubleshooting

- `404 models/embedding-001 is not found`
  - Cause: old embedding model name.
  - Fix: use `models/gemini-embedding-001` (already configured).

- `404 models/gemini-1.5-flash is not found`
  - Cause: model not available for your key/API version.
  - Fix: set `GEMINI_CHAT_MODEL=models/gemini-2.5-flash` in `.env`.

- `429 ResourceExhausted / Quota exceeded`
  - Cause: rate limit or daily quota reached.
  - Fix: wait for quota reset, reduce request frequency, or use a plan/model with available quota.

- No response visible in chat
  - Refresh the page once or restart Streamlit.
  - Confirm `.env` is loaded and model name is valid.

## Security Notes

- Never commit `.env` to GitHub.
- Rotate your API key immediately if it is exposed.

## Roadmap Ideas

- Multi-page crawling support
- Source citations in each answer
- Caching of processed websites
- Export chat history

## Contributing

Contributions are welcome. Open an issue first to discuss major changes.

## License and contact

[MIT](LICENSE) for original code. External models, data and media retain their own terms. [Aman Kumar Singh](https://github.com/amansingh1426) · [Report an issue](https://github.com/amansingh1426/Website-Query-Assistant/issues)
