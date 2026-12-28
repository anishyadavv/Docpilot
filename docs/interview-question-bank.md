# DocPilot practice questions

**What is RAG?** Retrieval finds relevant text. Generation uses it to answer the question.

**Why split text?** A short passage can isolate the relevant topic and reduce the amount of text sent to Gemini.

**Why 120 words with 20 words of overlap?** These are starting values. Overlap keeps some context across boundaries. I would compare other sizes on longer documents.

**What is TF-IDF?** It weights words by how often they occur in a passage and how rare they are across passages.

**What does cosine similarity measure?** It compares the direction of two vectors. A higher score means a closer match in weighted vocabulary.

**Why three passages?** It gives the model a few candidates while keeping the prompt short. More passages can add irrelevant text.

**What happens with no matches?** The app returns a fixed fallback without calling Gemini. A weak positive match still goes to Gemini, which is instructed to decline unsupported questions.

**What is hit@3?** The fraction of answerable questions where at least one of the first three chunks comes from the expected file. A file match can still contain the wrong paragraph.

**Can keyword checks prove correctness?** No. An answer could mention 24 and 15 but swap their meanings.

**What would you improve first?** For repeated queries I would build the index on upload. For missed synonyms I would test embeddings against the same questions.
