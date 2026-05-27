import unittest

from industry_agent_lab.data.domain_notes import load_domain_notes
from industry_agent_lab.retrieval.chunk_text import split_domain_notes
from industry_agent_lab.retrieval.tfidf_index import build_tfidf_index, search_chunks


class TestRetrieval(unittest.TestCase):
    def test_search_returns_rag_eval_source(self) -> None:
        chunk_list = split_domain_notes(load_domain_notes())
        index = build_tfidf_index(chunk_list)

        result_list = search_chunks(index, "RAG hallucination grounding evaluation", top_k=1)

        self.assertEqual(result_list[0].source_id, "rag_eval_001")

    def test_empty_chunks_raise_error(self) -> None:
        with self.assertRaises(ValueError):
            build_tfidf_index([])


if __name__ == "__main__":
    unittest.main()
