"""Run Docling Path A locally on the fully annotated pages, without VLM or approval."""
import argparse
import json
import os
from pathlib import Path

from quality_audit import ROOT, digest, rows, structure


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    import pymupdf
    from rag.ingest.table_figure.common import page_words
    from rag.ingest.table_figure.extract_docling import run_docling, docling_version
    from rag.ingest.table_figure.path_a import build_table
    from rag.ingest.table_figure.table_build import header_path, table_id_for

    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    labels = list(rows(ROOT/"labels/structure_pages.jsonl"))
    docs = json.loads((ROOT/"docs.json").read_text(encoding="utf-8"))
    results, details = [], []
    for doc in sorted({t["doc"] for t in labels}):
        file = args.eval_dir/docs[doc]["file"]
        if digest(file) != docs[doc]["sha256"]:
            raise ValueError(doc)
        pages = sorted({t["page"] for t in labels if t["doc"] == doc})
        parsed, info = run_docling(file, pages, cache_dir=args.cache)
        cells = []
        with pymupdf.open(file) as pdf:
            for page in pages:
                words = page_words(pdf[page-1], page)
                for index, region in enumerate(parsed[page]["tables"], 1):
                    res = build_table(region, page, table_id_for(page, index), words)
                    table = res.table
                    details.append(dict(doc=doc, page=page, table=index, diagnostics=res.diagnostics,
                                        review=table["review"]))
                    by_id = {c["cell_id"]: c for c in table["cells"]}
                    for cell in table["cells"]:
                        path = header_path(cell, by_id)
                        if not cell["is_header"] and path["row"] and path["col"] and cell["text"].strip():
                            cells.append(dict(page=page, table=index, value=cell["text"], **path))
        results.append(dict(doc=doc, cells=cells, run=info))
    scores, errors = structure(labels, results)
    report = dict(docling=docling_version(), pymupdf=pymupdf.VersionBind, scores=scores,
                  predictions=results, details=details, diff=errors)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(docling_version(), len(details), scores["total"], scores["D1"], scores["D6"])


if __name__ == "__main__":
    main()
