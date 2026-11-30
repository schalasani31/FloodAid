# FloodAid

FloodAid is a Django web application that helps people find information about flood recovery. Its conversational interface covers topics such as drinking water safety, mold cleanup, generator hazards, and mental health resources after flooding.

## How it works

- **Chat.** Ask questions in plain language. FloodAid searches its local knowledge base for relevant passages and can use Google Gemini to generate and stream a response.
- **Source references.** The chat can surface links to retrieved resources. Gemini can supplement those resources with general knowledge. If Gemini is unavailable, FloodAid can fall back to a relevant excerpt when one is available.
- **Knowledge management.** Maintainers can import local documents, ingest public web pages, and manage source metadata in Django admin. Documents and searchable chunks are stored in SQLite.

## Run locally

You need Python 3.11 or later and Git. Run these commands from a terminal:

```text
git clone https://github.com/schalasani31/FloodAid.git
cd FloodAid
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash or Zsh. Then run:

```text
python -m pip install -r requirements.txt
python manage.py migrate
python manage.py sync_knowledge
python manage.py runserver
```

Open [FloodAid](http://127.0.0.1:8000/) or go directly to the [chat](http://127.0.0.1:8000/chat/).

For Gemini-generated responses, create a local `.env` file next to `manage.py` and set `GEMINI_API_KEY` to your Google AI Studio API key. You can also set `GEMINI_MODEL` and `GEMINI_FAST_MODEL` to model IDs available to your account. Restart the server after editing the file.

## Manage sources and run tests

| Command | Purpose |
| --- | --- |
| `python manage.py sync_knowledge` | Import or refresh local documents from `knowledge/`. |
| `python manage.py ingest_urls` | Import the sources listed in `knowledge/sources.json`. |
| `python manage.py ingest_url URL` | Import or refresh a single public HTML page. |
| `python manage.py createsuperuser` | Create an account for the Django admin at `/admin/`. |
| `python manage.py test` | Run the Django test suite. |

The `chat/` app contains the chat interface, retrieval pipeline, ingestion commands, and knowledge models. The `home/` app serves the landing page, and `floodAid/` contains the Django project settings and URL configuration.

## Acknowledgments

FloodAid was adapted from **2340 Group Project 3**, originally developed by [Team 4](https://github.com/annabethhoyal/2340_Project3_Team4).
