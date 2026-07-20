from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer

class EmbeddingIndex:
    '''
    Wraps an embedding model plus pre-computed,
    L2-normalized chunk embeddings.
    '''

    def __init__(self, model_name: str, chunks: List[dict]):
        print('Loading embedding model...')
        self.model = SentenceTransformer(model_name)
        self.chunks = chunks

        texts = [c['text'] for c in chunks]
        raw_embeddings = self.model.encode(texts,
                                           batch_size=32,
                                           show_progress_bar=True,
                                           convert_to_numpy=True)
        
        self.embeddings = self._normalize(raw_embeddings)

        print('Embedding model ready.')

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors,
                               axis=1,
                               keepdims=True)
        
        norms[norms == 0] = 1e-10
        return vectors / norms
    
    def _encode_query(self, query: str) -> np.ndarray:
        vec = self.model.encode(query,
                                convert_to_numpy=True)
        
        norm = np.linalg.norm(vec)
        return vec / (norm if norm > 0 else 1e-10)
    
    def search(self,
               query: str,
               top_k: int = 2,
               threshold: float = 0.35) -> List[dict]:
        query_vec = self._encode_query(query)
        # Cosine Similarity, since both sides are normalized
        scores = self.embeddings @ query_vec

        top_indices = np.argsort(scores)[::-1][:top_k]

        return [
            {
                'text': self.chunks[i]['text'],
                'source': self.chunks[i]['source'],
                'score': float(scores[i])
            }
            for i in top_indices
            if scores[i] >= threshold
        ]