# Verification

Run `python -m unittest discover -s tests`. Score annotated rankings with `python evaluate.py rankings.jsonl`. Each line has expected and retrieved chunk IDs, e.g. `{"relevant":["a"],"retrieved":["b","a"]}`. Compare against keyword rankings on the same frozen queries. Recall@4 and MRR@4 measure retrieval only.

Use `docker build -t rag . && docker run --env-file .env -p 8501:8501 rag`. Demo capture pending — ask a question grounded in a permitted page. Next, audit answer citations separately.
