from dotenv import load_dotenv
load_dotenv()
import os
os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY")

from rag_pipeline import (
    load_or_build_vectorstore,
    build_hybrid_retriever,
    get_llm,
    rewrite_query,
)

vs, chunks = load_or_build_vectorstore()
retriever = build_hybrid_retriever(vs, chunks)
llm = get_llm()

q = "Did you run away from Boston?"
rewritten = rewrite_query(q, llm)
print(f"Rewritten: {rewritten}\n")

docs = retriever.invoke(rewritten)
for i, d in enumerate(docs):
    marker = " ← DEPARTURE CHUNK" if "inclin'd to leave Boston" in d.page_content else ""
    print(f"[{i+1}] ({len(d.page_content)} chars) {d.page_content[:120]}{marker}")