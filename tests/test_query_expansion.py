"""이슈 #59: 질문 표현과 원문 단어가 다르면 동의어·약칭으로 한 번 더 찾는다."""
import unittest
from unittest.mock import patch

from rag.contracts import DocumentRef, NodeResult, RetrievalCandidate, RetrievalCandidates, RetrievalRequest
from rag.nodes.retrieve_evidence import retrieve_evidence
from rag.retrieval.bm25 import BM25Retriever
from rag.retrieval.query_expansion import expand_query
from tests.test_document_qa import WorkflowFixture

CHUNKS = [
    dict(chunk_id="audit", doc_id="doc", version_sha256="v1", search_text="지적사항에 대한 시정조치와 재발방지 대책을 마련하였다."),
    dict(chunk_id="budget", doc_id="doc", version_sha256="v1", search_text="2025년 총사업비 편성 현황"),
]


class ExpandQueryTests(unittest.TestCase):
    def test_known_terms_add_their_synonyms_once(self):
        self.assertEqual(expand_query("감사 지적에 어떻게 대응했나"),
                         "감사 지적에 어떻게 대응했나 지적사항 시정조치 재발방지 개선조치 조치 대책 조치결과")

    def test_unknown_question_has_no_expansion(self):
        self.assertIsNone(expand_query("회의는 언제 열렸나"))

    def test_expanded_query_reaches_source_words_the_question_lacks(self):
        retriever = BM25Retriever(CHUNKS)
        scope = [DocumentRef("doc", "v1")]
        def search(text):
            result = retrieve_evidence(RetrievalRequest("r", text, scope, "bm25-baseline-v1"), retriever, top_k=3)
            return [c.chunk_id for c in result.data.candidates]
        self.assertEqual(search("감사 대응"), [])
        self.assertEqual(search(expand_query("감사 대응"))[0], "audit")


class DocumentQARetryTests(WorkflowFixture):
    def hits(self, *ids):
        return NodeResult("success", RetrievalCandidates("request", [
            RetrievalCandidate(i, "doc", "v1", n, {"bm25_score": 1.0}) for n, i in enumerate(ids, 1)], {}, "test"), {}, None)

    def run_with(self, question, results):
        self.task.question = question
        with patch("rag.workflows.document_qa.retrieve_evidence", side_effect=results) as search:
            state = self.workflow._retrieve({"task": self.task})
        return state["n01"], [c.args[0].search_text for c in search.call_args_list]

    def test_empty_first_search_retries_with_expanded_terms(self):
        n01, texts = self.run_with("감사 지적에 어떻게 대응했나", [self.hits(), self.hits("source")])
        self.assertEqual(texts, ["감사 지적에 어떻게 대응했나", expand_query("감사 지적에 어떻게 대응했나")])
        self.assertEqual([c.chunk_id for c in n01.data.candidates], ["source"])

    def test_no_retry_when_first_search_found_something_or_nothing_to_add(self):
        n01, texts = self.run_with("감사 대응", [self.hits("source")])
        self.assertEqual(len(texts), 1)
        n01, texts = self.run_with("회의는 언제 열렸나", [self.hits()])
        self.assertEqual((len(texts), n01.data.candidates), (1, []))

    def test_failed_retry_keeps_the_empty_first_result(self):
        n01, texts = self.run_with("감사 대응", [self.hits(), self.error()])
        self.assertEqual((len(texts), n01.status, n01.data.candidates), (2, "success", []))


if __name__ == "__main__":
    unittest.main()
