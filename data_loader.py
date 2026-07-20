import os
from typing import List, Dict

def read_documents(folder: str) -> List[Dict]:
    """Reads all .txt files in a folder into {'text', 'source'} dicts."""
    if not os.path.isdir(folder):
        raise FileNotFoundError(f'Data folder not found: {folder}')
    
    documents = []

    for docname in sorted(os.listdir(folder)):
        if not docname.endswith('.txt'):
            continue
        path = os.path.join(folder, docname)

        with open(path, mode='r', encoding='utf-8') as f:
            text = f.read()

        documents.append({
            'text': text,
            'source': docname
        })

    if not documents:
        raise ValueError(f'No .txt documents found in {folder}')
    
    return documents

def split_text(documents: List[Dict],
               chunk_size: int = 100,
               overlap: int = 20) -> List[Dict]:
    """
    Splits each document into overlapping word chunks.
    Each chunk keeps a reference to its source document (needed for citations).
    """

    if overlap > chunk_size:
        raise ValueError(f'Overlap must be smaller than chunk_size\n Overlap: {overlap} Chunk Size: {chunk_size}')
    
    chunks = []
    
    for doc in documents:
        words = doc['text'].split()
        start = 0

        while start < len(words):
            end = start + chunk_size
            chunk_text = ' '.join(words[start:end])

            if chunk_text.strip():
                chunks.append({
                    'text': chunk_text,
                    'source': doc['source']
                })

            start += chunk_size - overlap

    return chunks