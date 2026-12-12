import unittest
from unittest.mock import Mock, patch

from rag.contracts import DocumentRef
from rag.retrieval.bm25 import BM25Retriever
from rag.retrieval.dense import DenseRetriever
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.profile import retrieval_profile, retriever_profile
from rag.workflows.claim_verification import ClaimReviewTask, ClaimVerificationWorkflow

from test_dense_retrieval import FakeEmbedder, chunk


class RetrievalProfileTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [chunk("a", "2025년 예산은 120백만원이다.")]
        self.bm25 = BM25Retriever(self.chunks)
        self.dense = DenseRetriever(self.chunks, FakeEmbedder())

    def retrievers(self):
        return (("bm25-baseline-v1", self.bm25),
                ("hybrid-rrf-v1", HybridRetriever(self.bm25, self.dense)),
                ("dense-v1", HybridRetriever(self.bm25, self.dense, mode="dense")))

    def test_claim_verification_records_the_active_retriever_profile(self):
        for expected, retriever in self.retrievers():
            with self.subTest(profile=expected), patch(
                    "rag.workflows.claim_verification.retrieve_evidence",
                    return_value=Mock(status="error")) as search:
                workflow = ClaimVerificationWorkflow(retriever, {}, {}, Mock(provider="local", model="m",
                                                     base_url="http://localhost:11434", timeout=1))
                workflow.run(ClaimReviewTask("req", ["2025년 예산은 120백만원이다."],
                                             [DocumentRef("doc-a", "v1")]))
                self.assertEqual(search.call_args.args[0].retrieval_profile, expected)

    def test_workspace_and_workflow_profiles_agree(self):
        for expected, retriever in self.retrievers():
            with self.subTest(profile=expected):
                mode = getattr(retriever, "mode", "bm25")
                self.assertEqual(retrieval_profile(mode), expected)
                self.assertEqual(retriever_profile(retriever), expected)
        self.assertEqual(retriever_profile(self.bm25, "bm25-review-v1"), "bm25-review-v1")


if __name__ == "__main__":
    unittest.main()
