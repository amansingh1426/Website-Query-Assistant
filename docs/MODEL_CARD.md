# Website retrieval

Inference only. Gemini embeds chunks, FAISS retrieves four candidates and a hosted chat model generates answers. No custom weights or training data. Provider revisions and live website changes affect repeatability. Freeze licensed page snapshots, record chunk IDs and model versions, and separate development and evaluation sites. Retrieved text is untrusted and may contain misleading instructions. Enforce outbound network restrictions for shared deployments.
