# Explaining DocPilot

I built a small RAG app that answers questions about uploaded documents. FastAPI accepts files and extracts their text. I split the text into overlapping chunks, rank them using TF-IDF and cosine similarity, and send up to three matches to Gemini. Users can compare the answer with the retrieved passages.

## Walk through one example

Upload the HR policy. Ask how much earned leave carries over. Search matches "earned leave" and returns the policy. The model needs to distinguish the 24 days granted annually from the 15 days allowed to carry over.

## Explain the evaluation

I wrote ten questions for four sample documents. For eight questions I know the source file. I check how often it appears in the first three results. Then I can check generated answers for required terms and test whether the app declines two questions without supporting evidence.

If the answer is wrong, I first inspect the passages. Missing evidence points to parsing, chunking or retrieval. If the evidence is there, I inspect the prompt and model response.

## Be honest about scope

This is a single-user demo. The sample set is small. I would add paraphrases and similar-looking documents before deciding whether semantic embeddings improve retrieval.
