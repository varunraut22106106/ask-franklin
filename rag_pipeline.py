import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from langchain_core.documents import Document


class ThresholdSemanticChunker:
    def __init__(self, model_name="all-MiniLM-L6-v2", threshold=0.7):
        self.model = SentenceTransformer(model_name)
        self.threshold = threshold

    def _split_into_sentences(self, text: str):
        raw = [line.strip() for line in text.split("\n") if line.strip()]
        sentences = []
        for line in raw:
            parts = re.split(r'(?<=[.!?])\s+', line)
            sentences.extend([p.strip() for p in parts if p.strip()])
        return sentences

    def split(self, text: str):
        sentences = self._split_into_sentences(text)
        if not sentences:
            return []
        if len(sentences) == 1:
            return sentences

        embeddings = self.model.encode(sentences)
        chunks = []
        current_chunk = [sentences[0]]

        for i in range(1, len(sentences)):
            sim = cosine_similarity([embeddings[i - 1]], [embeddings[i]])[0][0]
            if sim >= self.threshold:
                current_chunk.append(sentences[i])
            else:
                chunks.append(" ".join(current_chunk))
                current_chunk = [sentences[i]]

        chunks.append(" ".join(current_chunk))
        return chunks

    def split_documents(self, documents):
        result = []
        for doc in documents:
            chunks = self.split(doc.page_content)
            for chunk_text in chunks:
                result.append(
                    Document(
                        page_content=chunk_text,
                        metadata=doc.metadata.copy() if doc.metadata else {}
                    )
                )
        return result
    
    
if __name__ == "__main__":
    from langchain_community.document_loaders import TextLoader
    from config import DATA_PATH, CHUNK_THRESHOLD

    docs = TextLoader(DATA_PATH).load()
    print(f"Loaded {len(docs)} document(s), {sum(len(d.page_content) for d in docs)} chars")

    chunker = ThresholdSemanticChunker(threshold=CHUNK_THRESHOLD)
    chunks = chunker.split_documents(docs)

    print(f"Produced {len(chunks)} chunks")
    for i, c in enumerate(chunks[:3]):
        print(f"\n--- Chunk {i+1} ({len(c.page_content)} chars) ---")
        print(c.page_content[:300])