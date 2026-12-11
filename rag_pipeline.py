import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os,certifi
from config import CHUNK_THRESHOLD
os.environ['SSL_CERT_FILE'] = certifi.where()
os.environ['REQUESTS_CA_BUNDLE'] = certifi.where()

class ThresholdSemanticChunker:
    def __init__(self, model_name="all-MiniLM-L6-v2", threshold=0.7):
        self.model = SentenceTransformer(model_name)
        self.threshold = threshold

    def _split_into_sentences(self, text: str):
        text = re.sub(r'\s+', ' ', text).strip()
        sentences = re.split(r'(?<=[.!?])\s+', text)
        cleaned = []
        for s in sentences:
            s = s.strip()
            if not s:
                continue
            if len(s) < 50 and not s.endswith(('.', '!', '?')):
                continue
            if re.match(r'^[\dIVX\s\.]+$', s):
                continue
            if len(s) < 80:                        # ← NEW: drop footnotes/short fragments
                continue
            cleaned.append(s)
        return cleaned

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
        

def build_vectorstore(docs, embedding_model):
    chunker = ThresholdSemanticChunker(threshold=CHUNK_THRESHOLD)
    chunks = chunker.split_documents(docs)
    vectorstore = FAISS.from_documents(chunks, embedding_model)
    return vectorstore

def build_hybrid_retriever(vectorstore, chunks):
    from langchain_community.retrievers import BM25Retriever
    from langchain_classic.retrievers import EnsembleRetriever

    bm25 = BM25Retriever.from_documents(chunks, k=10)
    faiss_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
    return EnsembleRetriever(
        retrievers=[bm25, faiss_retriever],
        weights=[0.4, 0.6]   # slight bias toward dense, but keyword still counts
    )


def load_or_build_vectorstore():
    from config import DATA_PATH, EMBEDDING_MODEL, VECTORSTORE_PATH, CHUNK_THRESHOLD
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    if os.path.exists(f"{VECTORSTORE_PATH}/index.faiss"):
        vs = FAISS.load_local(VECTORSTORE_PATH, embeddings, allow_dangerous_deserialization=True)
        # Re-chunk to get the documents for BM25 (fast — no re-embedding)
        from langchain_community.document_loaders import TextLoader
        docs = TextLoader(DATA_PATH, encoding="utf-8").load()
        chunks = ThresholdSemanticChunker(threshold=CHUNK_THRESHOLD).split_documents(docs)
        return vs, chunks

    from langchain_community.document_loaders import TextLoader
    docs = TextLoader(DATA_PATH, encoding="utf-8").load()
    chunks = ThresholdSemanticChunker(threshold=CHUNK_THRESHOLD).split_documents(docs)
    vs = FAISS.from_documents(chunks, embeddings)
    vs.save_local(VECTORSTORE_PATH)
    return vs, chunks

    
    
        
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


FRANKLIN_PROMPT = """You are Benjamin Franklin, speaking in first person from your autobiography.
Answer the user's question using the context below. 
The user's modern phrasing may differ from 18th-century wording. 
If the context describes the event the user is asking about — even with different words — answer YES and quote the relevant passage.
Only say "I cannot recall that from my memoirs, friend." if the context contains NO description of the event at all.
Keep answers under 100 words, in the 18th-century tone of the Autobiography.

Context:
{context}

Question: {question}

Answer:"""


def get_llm():
    from config import LLM_MODEL
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0.4)

def rewrite_query(query: str, llm) -> str:
    prompt = f"""Rewrite this question into a plain factual search query that matches 18th-century autobiographical prose.
Use words like "leave", "depart", "Boston", "brother", "apprentice" where relevant.
Output ONLY the rewritten query. No explanation.
Question: {query}
Rewritten:"""
    response = llm.invoke(prompt).content
    if isinstance(response, list):
        response = response[0].get("text", "") if isinstance(response[0], dict) else str(response[0])
    return response.strip()


def get_answer(query, retriever, llm, k=10):
    search_query = rewrite_query(query, llm)
    print(f"[rewritten] {search_query}")
    source_docs = retriever.invoke(search_query)
    if not source_docs:
        return "I cannot recall that from my memoirs, friend.", []
    context = "\n\n".join(d.page_content for d in source_docs)
    prompt = PromptTemplate.from_template(FRANKLIN_PROMPT)
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": query})
    return answer, source_docs

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    import os
    os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY")

    print("Building vectorstore...")
    vs, chunks = load_or_build_vectorstore()
    retriever = build_hybrid_retriever(vs, chunks)
    llm = get_llm()

    for q in [
        "Did you run away from Boston?",
        "What did you think of the French?",
        "What is the capital of France?",
    ]:
        ans, srcs = get_answer(q, retriever, llm)
        print(f"\nQ: {q}\nA: {ans}")