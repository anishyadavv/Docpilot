# DocPilot

A small document Q&A app for one local user. Read rag.py first, then main.py and evaluate.py.

## Try it

From the project root with Python 3.10+ and uv installed, run

    uv sync
    uv run uvicorn main:app

Open http://127.0.0.1:8000 and upload data/sample_docs/hr_leave_policy.md. Ask "How many days of earned leave can I carry forward?" Look for 15 days in the retrieved passage.

Without a key you get search results. For generated answers, set GEMINI_API_KEY and optionally GEMINI_MODEL_ID in the root .env and restart. Gemini receives the question, filenames and selected passages. Use non-sensitive files. All visitors share the same in-memory documents. A repeated filename replaces its text and restarting clears uploads.

## How it works

1. parsers.py extracts text from TXT, Markdown, PDF or DOCX. Scanned images require OCR elsewhere.
2. rag.py splits text into 120-word chunks with 20 words of overlap.
3. TF-IDF gives more weight to distinctive words. Cosine similarity ranks chunks against the question. Up to three positive matches go to Gemini.
4. The page displays the answer and retrieved passages so you can check the evidence.

The index is rebuilt per question for simplicity. This suits small collections and can miss paraphrases.

## Evaluate

    uv run python -m pytest -q
    uv run python evaluate.py
    uv run python evaluate.py --answers

The second command checks whether the expected file appears in the top three passages for eight answerable questions. The last command also uses Gemini when passages match and may incur charges. It checks expected keywords and counts correct refusals on two unsupported questions. The sample documents are fictional and separate from your uploads.

With only four short documents, hit@3 is an easy test. Keyword checks can pass wrong answers or fail valid paraphrases. Inspect the passages and answers before drawing conclusions.

See [interview prep](docs/interview-prep.md) and [practice questions](docs/interview-question-bank.md).
