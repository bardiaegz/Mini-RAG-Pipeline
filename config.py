import os

DATA_FOLDER = os.getenv('RAG_DATA_FOLDER', 'data')
CHUNK_SIZE = 100
CHUNK_OVERLAP = 20
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
GENERATION_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
TOP_K = 2
SIMILARITY_THRESHOLD = 0.35
MAX_NEW_TOKENS = 100

SYSTEM_PROMPT = """
You are a RAG assistant.
 
Rules:
1. Answer ONLY using the provided context.
2. Do not use your own knowledge.
3. If the answer is not explicitly in the context, say:
"I don't know."
4. Give short answers.
"""
