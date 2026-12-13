"""Retrieval profile names shared by the workspace and the workflows."""

BM25_PROFILE = "bm25-baseline-v1"
_PROFILES = {"hybrid": "hybrid-rrf-v1", "dense": "dense-v1"}


def retrieval_profile(mode: str, bm25_profile: str = BM25_PROFILE) -> str:
    """Profile for a configured retrieval mode (`bm25`, `dense`, or `hybrid`)."""
    return _PROFILES.get(mode, bm25_profile)


def retriever_profile(retriever, bm25_profile: str = BM25_PROFILE) -> str:
    """Profile of the retriever N-01 will actually use.

    N-01 treats a retriever without `index_refs` as BM25, so this does the same.
    """
    if getattr(retriever, "index_refs", None) is None:
        return bm25_profile
    return retrieval_profile(getattr(retriever, "mode", "hybrid"), bm25_profile)
