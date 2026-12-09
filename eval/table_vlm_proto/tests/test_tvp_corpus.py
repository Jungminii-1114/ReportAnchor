"""코퍼스 선택, 네트워크 없는 다운로드, 합성 PDF 유형을 검증한다."""

import csv
import io
import json
from pathlib import Path
from urllib.error import HTTPError

import pymupdf
import pytest

from eval.table_vlm_proto import fetch_corpus
from eval.table_vlm_proto.common import BENCH_DIR, sha256_bytes
from eval.table_vlm_proto.corpus_manifest import (
    dataset_files,
    documents_for_tier,
    load_manifest,
    local_path,
    pages_for_tier,
    quick_pages,
)
from eval.table_vlm_proto.profile_pages import main as profile_main
from eval.table_vlm_proto.profile_pages import profile_pdf

PDF_BYTES = b"%PDF-1.7\nmock PDF\n"
URL = "https://example.test/corpus.pdf"


def test_manifest_documents_and_tiers():
    """매니페스트의 해시, 쪽 번호, 티어 경계를 확인한다."""
    manifest = load_manifest()
    docs = manifest["documents"]
    assert manifest["version"] == 1
    assert len(docs) == len({doc["id"] for doc in docs}) == 26
    assert all(len(doc["sha256"]) == 64 and int(doc["sha256"], 16) > 0 for doc in docs)
    assert sum(doc["pages"] for doc in docs) == 1422
    assert all("full" in doc["tiers"] for doc in docs)
    assert len(manifest["datasets"]) == 4

    quick = documents_for_tier(manifest, "quick")
    standard = documents_for_tier(manifest, "standard")
    holdout = {"samsung_sr2026", "keis_gri_full"}
    assert len(quick) == 14
    assert len(standard) == 23
    assert sum(len(pages_for_tier(doc, "quick")) for doc in quick) == 23
    assert {kind for doc in quick for kind in quick_pages(doc)} == set(range(1, 8))
    for tier in ("quick", "standard", "full"):
        assert holdout.isdisjoint(doc["id"] for doc in documents_for_tier(manifest, tier))
    assert {doc["id"] for doc in documents_for_tier(manifest, "holdout")} == holdout

    kistep = next(doc for doc in quick if doc["id"] == "kistep_plan2025")
    assert pages_for_tier(kistep, "quick") == [109, 111, 112, 114, 115]
    assert pages_for_tier(kistep, "standard") == sorted(
        {109, 111, 112, 114, 115} | {page for pages in kistep["page_types"].values() for page in pages}
    )
    assert pages_for_tier(kistep, "full") == list(range(1, 118))
    assert pages_for_tier({"pages": 40, "page_types": {}}, "standard") == list(range(1, 26))


def test_static_dataset_files_and_paths():
    """고정 파일, URL 인코딩, 저장 경로를 확인한다."""
    manifest = load_manifest()
    kdoc = dataset_files(manifest, "kdoc_ocrbench_v2", "quick")
    assert kdoc[:3] == ["tables.jsonl", "categories.jsonl", "licenses.csv"]
    assert len(kdoc[3:]) == 20
    assert all(path.startswith("pdfs/") and path.endswith(".pdf") for path in kdoc[3:])
    assert dataset_files(manifest, "sds_kopub_vdr", "quick") == []
    assert dataset_files(manifest, "sds_kopub_vdr", "full") == [
        "SDS-KoPub-QA.parquet", "SDS-KoPub-annotations.parquet",  # corpus parquet은 kopub.py가 원격 부분 읽기
    ]
    assert dataset_files(manifest, "k_dtcbench", "standard") == ["K-DTCBench.tsv", "License.txt"]
    assert dataset_files(manifest, "koocr_bench_v2", "holdout") == []
    assert local_path({"id": "report"}) == BENCH_DIR / "pdfs" / "report.pdf"
    assert local_path({"dataset_id": "bench", "path": "images/page.png"}) == (
        BENCH_DIR / "datasets" / "bench" / "images" / "page.png"
    )
    with pytest.raises(ValueError):
        local_path(("bench", "../outside.pdf"))

    dataset = manifest["datasets"][0]
    assert fetch_corpus.hf_url(dataset, "pdfs/한 글(1).pdf") == (
        "https://huggingface.co/datasets/ONTHEIT/KDoc-OCRBench-V2/resolve/"
        "e94ba5be6b3c6ec4fed85b0789fc73395f6930fb/pdfs/%ED%95%9C%20%EA%B8%80%281%29.pdf"
    )


def _write_jsonl(path, rows):
    """테스트용 인덱스 레코드를 JSONL에 쓴다."""
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def test_kdoc_indexed_tiers(tmp_path):
    """파일별 비례 할당, 등간격, 전체 PDF 선택을 확인한다."""
    manifest = load_manifest()
    rows = [
        {"pdf": f"pdfs/{category}-{i:03}.pdf", "category": category}
        for category, count in (("a", 103), ("b", 55), ("c", 42))
        for i in range(count)
    ]
    index = tmp_path / "categories.jsonl"
    _write_jsonl(index, reversed(rows))
    standard = dataset_files(manifest, "kdoc_ocrbench_v2", "standard", tmp_path)
    sampled = standard[3:]
    assert len(sampled) == len(set(sampled)) == 120
    assert [sum(path.startswith(f"pdfs/{category}-") for path in sampled) for category in "abc"] == [62, 33, 25]
    assert sampled[:3] == ["pdfs/a-000.pdf", "pdfs/a-001.pdf", "pdfs/a-003.pdf"]
    assert "pdfs/a-102.pdf" in sampled
    _write_jsonl(index, rows)
    assert dataset_files(manifest, "kdoc_ocrbench_v2", "standard", tmp_path) == standard

    with (tmp_path / "licenses.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["filename", "license"])
        writer.writerows((Path(row["pdf"]).name, "example license") for row in reversed(rows))
    assert dataset_files(manifest, "kdoc_ocrbench_v2", "full", tmp_path)[3:] == sorted(row["pdf"] for row in rows)


def test_koocr_indexed_tiers(tmp_path):
    """Quick id 매핑과 표 슬라이스의 Standard 표본을 확인한다."""
    manifest = load_manifest()
    dataset = next(item for item in manifest["datasets"] if item["id"] == "koocr_bench_v2")
    ids = dataset["files"]["quick"]["ids"]
    slices = dataset["files"]["standard"]["slices"]
    quick_rows = [
        {"id": entry_id, "image": f"imgs/한 글/{i}.png", "truth": {"type": "text"}}
        for i, entry_id in enumerate(ids)
    ]
    table_rows = [
        {"id": f"{name}/sample-{i:02}", "slice": name, "image": f"imgs/{name}/{i:02}.png",
         "truth": {"type": "table_grid"}}
        for name in (*slices, "gazette") for i in range(30)
    ]
    all_rows = quick_rows + table_rows
    _write_jsonl(tmp_path / "manifest.jsonl", reversed(all_rows))
    assert len(ids) == 15
    assert dataset_files(manifest, dataset["id"], "quick", tmp_path) == [
        "manifest.jsonl", *(row["image"] for row in quick_rows),
    ]
    standard = dataset_files(manifest, dataset["id"], "standard", tmp_path)[1:]
    assert len(standard) == 75
    for name in slices:
        sampled = [path for path in standard if path.startswith(f"imgs/{name}/")]
        assert len(sampled) == 25
        assert sampled[0] == f"imgs/{name}/00.png"
        assert sampled[-1] == f"imgs/{name}/29.png"
    full = dataset_files(manifest, dataset["id"], "full", tmp_path)
    assert full[0] == "manifest.jsonl"
    assert set(full[1:]) == {row["image"] for row in all_rows}


def _open_pdf(request, *, timeout):
    """요청 헤더 확인 후 고정 PDF 바이트를 응답한다."""
    assert request.full_url == URL
    assert request.get_header("User-agent") == fetch_corpus.USER_AGENT
    assert timeout > 0
    return io.BytesIO(PDF_BYTES)


def test_fetch_verified_pdf(tmp_path):
    """일치하는 PDF를 임시 파일에서 원자적으로 저장한다."""
    path = tmp_path / "nested" / "sample.pdf"
    digest = sha256_bytes(PDF_BYTES)
    result = fetch_corpus.fetch_file(URL, path, expected_sha256=digest, require_pdf=True, opener=_open_pdf)
    assert result["status"] == "ok"
    assert result["bytes"] == len(PDF_BYTES)
    assert result["sha256"] == digest
    assert result["seconds"] >= 0
    assert path.read_bytes() == PDF_BYTES
    assert list(path.parent.iterdir()) == [path]


def test_fetch_mismatch_preserves_files(tmp_path):
    """해시가 다른 응답은 격리하고 기존 파일과 격리본을 보존한다."""
    path = tmp_path / "sample.pdf"
    previous = b"%PDF-1.7\nprevious PDF\n"
    path.write_bytes(previous)
    digest = sha256_bytes(previous)
    for suffix in (".mismatch", ".1.mismatch"):
        result = fetch_corpus.fetch_file(
            URL, path, expected_sha256=digest, require_pdf=True, force=True, opener=_open_pdf
        )
        assert result["status"] == "hash_mismatch"
        assert result["sha256"] == sha256_bytes(PDF_BYTES)
        assert result["expected_sha256"] == digest
        assert Path(result["mismatch_path"]) == path.with_name(path.name + suffix)
        assert Path(result["mismatch_path"]).read_bytes() == PDF_BYTES
        assert path.read_bytes() == previous
    assert not list(tmp_path.glob("*.part"))


def test_fetch_retry_twice(tmp_path):
    """HTTP 429 두 번 뒤에 성공하며 대기 시간을 주입할 수 있다."""
    requests = []
    waits = []

    def opener(request, *, timeout):
        """두 번 제한 응답을 주고 PDF를 반환한다."""
        requests.append(request.full_url)
        if len(requests) <= 2:
            raise HTTPError(URL, 429, "Too Many Requests", None, io.BytesIO())
        return _open_pdf(request, timeout=timeout)

    result = fetch_corpus.fetch_file(URL, tmp_path / "sample.pdf", opener=opener, sleep=waits.append)
    assert result["status"] == "ok"
    assert requests == [URL] * 3
    assert waits == [5, 10]


def test_fetch_server_retry_limit(tmp_path):
    """서버 오류의 최대 재시도와 임시 파일 정리를 확인한다."""
    waits = []

    def opener(request, *, timeout):
        """항상 HTTP 503을 반환한다."""
        raise HTTPError(request.full_url, 503, "Service Unavailable", None, io.BytesIO())

    result = fetch_corpus.fetch_file(URL, tmp_path / "sample.pdf", opener=opener, sleep=waits.append)
    assert result["status"] == "failed"
    assert waits == [5, 10, 20, 40]
    assert not list(tmp_path.iterdir())


def test_fetch_cache_hit(tmp_path):
    """검증된 캐시가 있으면 요청하지 않는다."""
    path = tmp_path / "sample.pdf"
    path.write_bytes(PDF_BYTES)

    def opener(*_args, **_kwargs):
        """캐시 적중 시 호출되면 실패한다."""
        pytest.fail("다운로드 요청이 없어야 합니다.")

    result = fetch_corpus.fetch_file(
        URL, path, expected_sha256=sha256_bytes(PDF_BYTES), require_pdf=True, opener=opener,
    )
    assert result["status"] == "skipped_cached"
    assert result["bytes"] == len(PDF_BYTES)


def test_fetch_rejects_invalid_signature(tmp_path):
    """해시가 같아도 PDF 시그니처가 없으면 실패한다."""
    body = b"<html>error</html>"
    path = tmp_path / "sample.pdf"
    result = fetch_corpus.fetch_file(
        URL, path, expected_sha256=sha256_bytes(body), require_pdf=True,
        opener=lambda *_args, **_kwargs: io.BytesIO(body),
    )
    assert result["status"] == "failed"
    assert "PDF" in result["error"]
    assert not list(tmp_path.iterdir())


def test_fetch_cli_lists_and_resolves_dataset(tmp_path, monkeypatch, capsys):
    """목록 모드의 무기록 동작과 인덱스 선행 다운로드를 확인한다."""
    dataset = {
        "id": "koocr_bench_v2", "repo": "schift-io/koocr-bench-v2", "revision": "test",
        "files": {
            "always": ["manifest.jsonl"],
            "quick": {"index": "manifest.jsonl", "ids": ["tables/01"]},
        },
    }
    out = tmp_path / "bench"
    manifest_url = fetch_corpus.hf_url(dataset, "manifest.jsonl")
    image_path = "images/한 글.png"
    image_url = fetch_corpus.hf_url(dataset, image_path)
    requests = []

    def opener(request, *, timeout):
        """두 파일의 바이트를 메모리에서 반환한다."""
        requests.append(request.full_url)
        if request.full_url == manifest_url:
            return io.BytesIO(json.dumps({"id": "tables/01", "image": image_path}).encode())
        assert request.full_url == image_url
        return io.BytesIO(b"mock image bytes")

    monkeypatch.setattr(fetch_corpus, "load_manifest", lambda: {"documents": [], "datasets": [dataset]})
    monkeypatch.setattr(fetch_corpus, "_paced_opener", lambda: opener)
    args = ["--tier", "quick", "--only", "datasets", "--out", str(out)]
    assert fetch_corpus.main([*args, "--list"]) == 0
    output = capsys.readouterr().out
    assert manifest_url in output and "tables/01" in output
    assert not requests and not out.exists()

    assert fetch_corpus.main(args) == 0
    assert requests == [manifest_url, image_url]
    report = json.loads((out / "fetch_report.json").read_text(encoding="utf-8"))
    assert report["summary"] == {"ok": 2, "skipped_cached": 0, "failed": 0, "hash_mismatch": 0}
    assert report["items"][1]["sha256"] == sha256_bytes(b"mock image bytes")

    assert fetch_corpus.main([*args, "--list"]) == 0
    assert image_url in capsys.readouterr().out
    assert requests == [manifest_url, image_url]


@pytest.fixture
def synthetic_pdf(tmp_path):
    """글, 선으로 그린 표, 전면 이미지를 담은 PDF를 만든다."""
    path = tmp_path / "synthetic.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        for line in range(12):
            page.insert_text((40, 60 + 20 * line), "A text page with several readable words and no drawings.")

        page = doc.new_page()
        for x in (40, 140, 240):
            page.draw_line((x, 50), (x, 110))
        for y in (50, 70, 90, 110):
            page.draw_line((40, y), (240, y))
        for row in range(3):
            page.insert_text((50, 64 + 20 * row), f"Name {row}")
            page.insert_text((150, 64 + 20 * row), f"Value {row}")

        page = doc.new_page()
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 32, 32), 0)
        pixmap.clear_with(180)
        page.insert_image(page.rect, stream=pixmap.tobytes("png"), keep_proportion=False)
        page.set_rotation(90)
        doc.save(path)
    return path


def test_profile_pdf_classifies_synthetic_pages(synthetic_pdf):
    """각 쪽 후보와 지정 유형의 일치 여부를 확인한다."""
    text, table, scan = profile_pdf(synthetic_pdf, expected_types={7: [1], 4: [2]})
    assert text["char_count"] >= 200 and text["word_count"] > 0
    assert text["candidate_types"] == [7]
    assert text["agree"] is True
    assert table["table_count"] == 1
    assert table["candidate_types"] in ([1], [2])
    assert table["agree"] is False and table["expected_types"] == [4]
    assert scan["foreground_image_ratio"] == 0
    assert scan["full_page_image_ratio"] == 1
    assert scan["candidate_types"] == [6]
    assert scan["agree"] is None
    with pytest.raises(ValueError, match="1~3"):
        profile_pdf(synthetic_pdf, [0])


def test_profile_cli_writes_selected_pages(synthetic_pdf, tmp_path, capsys):
    """단일 PDF 모드의 쪽 선택, JSON, 요약 표를 확인한다."""
    output = tmp_path / "profile.json"
    assert profile_main(["--pdf", str(synthetic_pdf), "--pages", "1,3", "--out", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert [row["page"] for row in report["pages"]] == [1, 3]
    assert report["errors"] == []
    assert "agree" in capsys.readouterr().out

