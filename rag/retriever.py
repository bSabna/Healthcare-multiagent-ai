from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
import os


_vectorstore = None


def _get_vectorstore():
    global _vectorstore

    if _vectorstore is None:

        if not os.path.exists("rag/chroma_db"):
            raise RuntimeError(
                "Vector database not found. "
                "Run buildvectorstore.py first."
            )

        embedding = SentenceTransformerEmbeddings(
            model_name="all-MiniLM-L6-v2"
        )

        _vectorstore = Chroma(
            persist_directory="rag/chroma_db",
            embedding_function=embedding
        )

    return _vectorstore


def get_retriever():
    return _get_vectorstore().as_retriever(
        search_kwargs={"k": 3}
    )


def retrieve_context(query: str) -> str:
    docs = get_retriever().invoke(query)

    return "\n".join(
        [doc.page_content for doc in docs]
    )


def retrieve_with_scores(query: str, k: int = 3) -> list[dict]:

    vectorstore = _get_vectorstore()

    results = vectorstore.similarity_search_with_relevance_scores(
        query,
        k=k * 2
    )

    evidence = []
    seen_texts = set()

    for doc, score in results:

        text = doc.page_content.strip()

        if text in seen_texts:
            continue

        seen_texts.add(text)

        evidence.append({
            "source": doc.metadata.get("source", "Unknown"),
            "section": doc.metadata.get("section", "—"),
            "score": round(score, 2),
            "text": text
        })

        if len(evidence) == k:
            break

    return evidence
