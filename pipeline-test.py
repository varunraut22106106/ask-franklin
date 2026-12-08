from rag_pipeline import ThresholdSemanticChunker

if __name__ == "__main__":
    sample = """
    LangChain is a framework for building applications with LLMs.
    LangChain provides modular abstractions to combine LLMs with tools like OpenAI and Pinecone.
    You can create chains, agents, memory, and retrievers.
    The Eiffel Tower is located in Paris.
    France is a popular tourist destination.
    """

    chunker = ThresholdSemanticChunker(threshold=0.7)
    chunks = chunker.split(sample)

    for i, c in enumerate(chunks):
        print(f"Chunk {i+1}: {c}\n")