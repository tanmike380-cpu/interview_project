from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class SearchResult:
    """Represent one retrieved chunk."""

    source_id: str
    title: str
    text: str
    score: float


@dataclass
class TfidfIndex:
    """Simple TF-IDF index for local customer discovery notes."""

    vectorizer: TfidfVectorizer
    chunk_list: list[dict[str, str]]
    chunk_matrix: object


def build_tfidf_index(chunk_list: list[dict[str, str]]) -> TfidfIndex:
    """Build a TF-IDF index from chunks.

    Args:
        chunk_list: chunk dictionaries with a text field

    Returns:
        index containing the vectorizer and chunk matrix
    """
    if not chunk_list:
        raise ValueError("chunk_list must not be empty")

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    chunk_matrix = vectorizer.fit_transform([chunk["text"] for chunk in chunk_list])
    return TfidfIndex(
        vectorizer=vectorizer,
        chunk_list=chunk_list,
        chunk_matrix=chunk_matrix,
    )


def search_chunks(index: TfidfIndex, query: str, top_k: int = 3) -> list[SearchResult]:
    """Search chunks by cosine similarity.

    Args:
        index: TF-IDF index
        query: user question
        top_k: number of chunks to return

    Returns:
        ranked search results
    """
    if not query.strip():
        raise ValueError("query must not be empty")
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    query_matrix = index.vectorizer.transform([query])
    score_list = cosine_similarity(query_matrix, index.chunk_matrix)[0]
    ranked_indexes = score_list.argsort()[::-1][:top_k]

    result_list: list[SearchResult] = []
    for chunk_index in ranked_indexes:
        chunk = index.chunk_list[int(chunk_index)]
        result_list.append(
            SearchResult(
                source_id=chunk["source_id"],
                title=chunk["title"],
                text=chunk["text"],
                score=float(score_list[int(chunk_index)]),
            )
        )
    return result_list
