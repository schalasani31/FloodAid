# FloodAid: ingestion and Gemini setup

## Existing project

This Django app already has 18 Markdown knowledge files, SQLite document/chunk storage,
local hashing embeddings, a file-sync command, Django admin editing, and a Gemini chatbot pipeline.
Ingestion reuses the existing retrieval and storage. Later chat improvements add single-call streaming and general-knowledge answers when retrieved context is insufficient.
ChromaDB is not needed and is not a project dependency.

## How stories 2, 3, 5 and 6 connect

| Story | Existing implementation | How ingestion connects |
| --- | --- | --- |
| 2: Ask natural-language questions | `chat/views.py` accepts questions; the cleaned question searches the dataset directly, then Gemini writes the answer. | New imported documents can be found by those searches. |
| 3: Answers grounded in the dataset | `chat/answering/retrieval.py` finds passages; `generate.py` sends them to Gemini as preferred context, with general knowledge allowed to fill gaps; `fallback.py` quotes a matching passage if Gemini is unavailable. | Both ingestion methods save into that same dataset, including source URLs. |
| 5: Define and update the dataset | `sync_knowledge` updates local files; Django admin supports manual documents, review dates, and activation. | Reimporting a URL updates its existing document rather than duplicating it. |
| 6: At least two ingestion methods | File import already existed. | The new `ingest_url` command adds web-page scraping as a distinct second method. |

Retrieved context supports grounding, but answers can now include general knowledge beyond the dataset. The model is instructed to attribute claims only when a retrieved passage supports them.
Existing tests check that retrieved passages reach the answer prompt and missing matches are handled.

## Setup in VS Code (PowerShell)

Open the repository folder containing `manage.py`. Select `.venv` using
**Python: Select Interpreter**. In its terminal:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe manage.py migrate
```

## Gemini API key

The existing `floodAid/settings.py` loads `.env` and `chat/answering/llm.py` passes
`GEMINI_API_KEY` to Google's SDK. No chatbot rewrite is needed.

1. Create an API key in Google AI Studio: https://aistudio.google.com/apikey
2. Open the local `.env` next to `manage.py` and set `GEMINI_API_KEY=your_actual_key`.
3. Restart the development server after saving. Never commit or share `.env`.

The local `.env` has a blank key ready to fill in. The tracked `.env.example` remains a template.
Model choices still come from the existing `GEMINI_MODEL` and `GEMINI_FAST_MODEL` settings.
You can override them in `.env` if your account needs other models.
Without a valid key, the existing chatbot falls back to quoting dataset passages;
ingestion and retrieval do not require a key.

## Method 1: import local files

Add `.txt`, `.md`, or `.markdown` files under `knowledge/` and run:

```powershell
.\.venv\Scripts\python.exe manage.py sync_knowledge
```

This existing command creates/updates documents, chunks their text, and embeds it.
Unchanged files are skipped. Missing files are deactivated. `--dry-run` previews changes.
`--dir "path/to/folder"` uses another folder as the complete set of file-origin documents.

## Preload the knowledge base

Chatbot users never supply URLs. Developers preload both source types once:

```powershell
.\.venv\Scripts\python.exe manage.py sync_knowledge
.\.venv\Scripts\python.exe manage.py ingest_urls
```

The second command reads `knowledge/sources.json`, preconfigured with SAMHSA and Atlanta Watershed URLs
already cited by the local dataset. Edit that list to choose other sources.
The downloaded text is saved locally; questions do not trigger web scraping.
Rerun imports when you want to refresh content. A failed page is reported without
discarding successful imports or the existing local-file dataset.

## Method 2: scrape a web page

Web scraping downloads a page and extracts its readable text rather than requiring
you to copy it into a local file.

```powershell
.\.venv\Scripts\python.exe manage.py ingest_url "https://example.org/flood-recovery" --publisher "Example Agency"
```

Replace the example URL with the HTML page you want to import.
The command removes menus/scripts, extracts main text, and saves its title, publisher,
and original URL. It reuses the existing chunking/embedding code and SQLite storage.
Importing the same URL again updates one document. `sync_knowledge` leaves web documents alone.
You can use `--title "My title"` to override the page title.

Only set `--last-reviewed YYYY-MM-DD` after checking the source yourself.
Importing does not automatically mark information as reviewed. Changed content resets the review date.

This developer command fetches a single HTML page (up to 2 MB, 20-second network timeout).
It does not crawl links, render JavaScript, import PDFs, or bypass logins/access restrictions.

## Run and test

```powershell
.\.venv\Scripts\python.exe manage.py runserver
```

Open http://127.0.0.1:8000/chat/ and ask about an imported document.

```powershell
.\.venv\Scripts\python.exe manage.py test chat
```

The existing chatbot tests mock Gemini calls. New ingestion tests mock web downloads
and check extraction, citations, repeated imports, invalid pages, and coexistence with file sync.

## Direct retrieval and streaming

The chatbot now skips the Gemini question-planning call. It cleans the question,
runs the existing local crisis check, and searches the knowledge chunks directly.
For a matching question, one Gemini request generates the grounded answer.
Conversation history still reaches the answer model, but follow-up questions are no longer
rewritten before search. Include the topic in a follow-up for the best retrieval results.
Unmatched questions still go to Gemini for a general-knowledge answer; simple greetings are handled locally. If Gemini is unavailable, the existing sourced/no-answer fallback remains.

The chat page uses `/chat/ask/stream/` to display Gemini text chunks in the existing bubble
as they arrive. It saves the final reply after completion. The regular JSON and plain-form
routes still return complete answers. Restart the server and refresh the page after updating.

Answers should address the question naturally instead of saying "the provided sources do not mention".
Retrieved context is preferred where relevant; Gemini can fill gaps using general knowledge.
This relaxes strict dataset-only grounding. Source links represent retrieved references, not proof
that every generated claim came from those references. No additional Gemini planning call is used.
