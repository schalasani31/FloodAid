# Chatbot source documents (temporary)

The retriever in `chat/rag/retrieval.py` searches every `.md` / `.txt` file in this folder.

**These seed files only contain the short summaries from our Midterm B proposal.** They are
placeholders so the question-answering pipeline can run before the ingestion work
(Developer stories #5/#6) is done. Paste the full article text under each header (or let the
ingestion pipeline replace this folder) to get useful answers.

File format: header lines, one blank line, then the body. Separate paragraphs with blank lines.

    title: Article title
    source: Publication
    url: https://link-to-article
    language: en

    Body text...
