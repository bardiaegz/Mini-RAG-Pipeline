from config import (
    DATA_FOLDER,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL_NAME,
    GENERATION_MODEL_NAME,
    TOP_K,
    SIMILARITY_THRESHOLD,
    MAX_NEW_TOKENS,
    SYSTEM_PROMPT
)
from data_loader import read_documents, split_text
from embeddings import EmbeddingIndex
from generator import AnswerGenerator

class RAGPipeline:
    def __init__(self):
        documents = read_documents(DATA_FOLDER)
        chunks = split_text(documents,
                            chunk_size=CHUNK_SIZE,
                            overlap=CHUNK_OVERLAP)
        self.index = EmbeddingIndex(EMBEDDING_MODEL_NAME,
                                    chunks)
        self.generator = AnswerGenerator(GENERATION_MODEL_NAME,
                                         SYSTEM_PROMPT,
                                         MAX_NEW_TOKENS)
        
    def answer(self,
                query: str,
                top_k: int = TOP_K):
        results = self.index.search(query,
                                    top_k,
                                    SIMILARITY_THRESHOLD)
        if not results:
            return 'I don\'t know', [], []
        
        context = ' '.join(r['text'] for r in results)
        reply = self.generator.generate(query, context)

        return reply, [r["text"] for r in results], [r["score"] for r in results]

if __name__ == '__main__':
    questions = [
    "What is the minimum CPU and RAM required to deploy AetherFlow Enterprise?",
    "What are the exact restrictions and caps for daily meal reimbursements during corporate travel?",
    "Which company did Aetheris acquire in Fiscal Year 2024, and for how much?",
    "If David Kim travels to London for business, what is the maximum nightly lodging rate he can claim under company policy?",
    "Identify the employee who reports to Helena Rostova and holds a security-focused engineering role. What are their current project assignments?",
    "Does the technology stack used for the Core Customer Console align with any of the programming languages supported by the OmniLink SDK?",
    "What is the company's maternity and paternity leave policy?",
    "What is the name of the Director of Sales for the North American region?",
    "On what exact date (day, month, and year) was the acquisition of Solas Analytics finalized?",
    "Which specific database engine does Aetheris use to run its public marketing website?",
    ]

    rag = RAGPipeline()

    for q in questions:
        answer, used_context, scores = rag.answer(q)
        print(f"\nQ: {q}")
        print(f"Retrieved context: {used_context}\t {scores}")
        print(f"A: {answer}")