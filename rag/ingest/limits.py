"""Upload limits shared by the ingest script and the workspace status.

The page cap was 300 (2026-11-07, reason not recorded). Page count is not what makes ingest slow: a 461-page,
11 MB text PDF extracts and chunks in about 2 s with under 200 MB of memory. Slow inputs (many scanned pages
needing OCR, VLM mode) are bounded by the ingest timeout and the 30 MB size limit, so the cap is now only a
sanity bound against unexpectedly huge files.
"""

MAX_PDF_PAGES = 1000


def page_limit_message() -> str:
    return f"PDF는 1~{MAX_PDF_PAGES:,}페이지까지 업로드할 수 있습니다."
