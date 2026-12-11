from dotenv import load_dotenv
load_dotenv()
import os

import certifi, os
os.environ['SSL_CERT_FILE'] = certifi.where()
os.environ['REQUESTS_CA_BUNDLE'] = certifi.where()
os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY")

from rag_pipeline import load_or_build_vectorstore

vs,chunks = load_or_build_vectorstore()
print("Total vectors in FAISS:", vs.index.ntotal)

queries = [
    "Did you run away from Boston?",
    "Why did Franklin leave Boston?",
    "Franklin's departure from Boston as a young man",
]
for q in queries:
    docs = vs.as_retriever(search_kwargs={"k": 5}).invoke(q)
    print(f"\n=== {q} ===")
    for d in docs[:3]:
        print(" →", d.page_content[:160].replace("\n", " "))