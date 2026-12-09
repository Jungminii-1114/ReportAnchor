"""문서와 데이터셋을 내려받아 검증하고 코퍼스에 저장한다."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from http.client import HTTPException
from itertools import count
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urlsplit
from urllib.request import Request, urlopen

from eval.table_vlm_proto.common import BENCH_DIR, sha256_file
from eval.table_vlm_proto.corpus_manifest import (
    TIERS,
    dataset_files,
    documents_for_tier,
    load_manifest,
    local_path,
)
from eval.table_vlm_proto.vlm_client import (
    _DEFAULT_MAX_RETRIES,
    _RETRYABLE_HTTP_STATUS,
    _RETRYABLE_TRANSFER,
    _check_content_length,
    _retry_delay,
)

USER_AGENT = "Mozilla/5.0 (reportanchor-bench)"


def hf_url(dataset, path) -> str:
    """데이터셋 리비전에 고정된 파일 URL을 만든다."""
    return f"https://huggingface.co/datasets/{dataset['repo']}/resolve/{dataset['revision']}/{quote(path)}"


def _dataset_revision(url: str) -> str | None:
    """Hugging Face 데이터셋 파일 URL에서 리비전을 읽는다."""
    parts = urlsplit(url)
    if parts.hostname != "huggingface.co" or not parts.path.startswith("/datasets/"):
        return None
    _, _, resolution = parts.path.partition("/resolve/")
    revision, separator, filename = resolution.partition("/")
    return unquote(revision) if revision and separator and filename else None


def _write_json_atomically(path: Path, record: dict, *, indent: int | None = None) -> None:
    """다운로드 메타데이터나 보고서를 완성한 뒤 교체한다."""
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _match_revision(path: Path, record: dict) -> bool:
    """기존 파일의 리비전과 해시를 대조하고 메타데이터 없는 파일은 처음 한 번 등록한다."""
    try:
        return json.loads(path.read_text(encoding="utf-8")) == record
    except FileNotFoundError:
        _write_json_atomically(path, record)
        return True
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False


def fetch_file(
    url: str,
    destination: Path,
    *,
    expected_sha256: str | None = None,
    require_pdf=False,
    force=False,
    opener=urlopen,
    sleep=time.sleep,
    max_retries: int = _DEFAULT_MAX_RETRIES,
) -> dict:
    """파일을 임시 경로에서 검증하고 상태, 해시, 크기, 시간을 반환한다."""
    destination = Path(destination)
    start = time.monotonic()
    result = {"url": url, "path": str(destination), "status": "failed", "bytes": 0, "sha256": None}
    part = None

    try:
        if max_retries < 0:
            raise ValueError("max_retries는 0 이상이어야 합니다.")
        revision = _dataset_revision(url) if expected_sha256 is None else None
        metadata_path = destination.with_name(f"{destination.name}.meta.json")
        if not force and destination.is_file() and destination.stat().st_size:
            cached_digest = sha256_file(destination)
            matches = expected_sha256 is None or cached_digest == expected_sha256
            if matches and (not require_pdf or _is_pdf(destination)):
                if not revision or _match_revision(metadata_path, {"url": url, "revision": revision, "sha256": cached_digest}):
                    result.update(status="skipped_cached", bytes=destination.stat().st_size, sha256=cached_digest)
                    return result

        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix=f"{destination.name}.", suffix=".part", delete=False
        ) as temporary:
            part = Path(temporary.name)
        _download(url, part, opener, sleep, max_retries)
        result.update(bytes=part.stat().st_size, sha256=sha256_file(part))

        if expected_sha256 is not None and result["sha256"] != expected_sha256:
            mismatch = _save_mismatch(part, destination)
            result.update(status="hash_mismatch", mismatch_path=str(mismatch), expected_sha256=expected_sha256)
        elif require_pdf and not _is_pdf(part):
            result["error"] = "PDF 시그니처가 없습니다."
        elif not result["bytes"]:
            result["error"] = "빈 응답입니다."
        else:
            if revision:
                _write_json_atomically(metadata_path, {"url": url, "revision": revision, "sha256": result["sha256"]})
            part.replace(destination)
            result["status"] = "ok"
    except HTTPError as exc:
        result.update(error=f"HTTP {exc.code}", http_status=exc.code)
    except (OSError, ValueError, HTTPException) as exc:
        result["error"] = str(exc)
    finally:
        if part is not None:
            part.unlink(missing_ok=True)
        result["seconds"] = round(time.monotonic() - start, 3)
    return result


def _is_pdf(path):
    """파일 첫 5바이트가 PDF 시그니처인지 확인한다."""
    with path.open("rb") as stream:
        return stream.read(5) == b"%PDF-"


def _download(url, path, opener, sleep, max_retries):
    """일시적인 HTTP 응답과 연결·전송 오류에서 다운로드를 재시도한다."""
    request = Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(max_retries + 1):
        try:
            with opener(request, timeout=60) as response, path.open("wb") as target:
                shutil.copyfileobj(response, target, length=1 << 20)
                _check_content_length(getattr(response, "headers", {}), target.tell())
            return
        except HTTPError as exc:
            retry_after = (exc.headers or {}).get("Retry-After")
            exc.close()
            if exc.code not in _RETRYABLE_HTTP_STATUS or attempt == max_retries:
                raise
            delay = _retry_delay(attempt, retry_after)
        except _RETRYABLE_TRANSFER:
            if attempt == max_retries:
                raise
            delay = _retry_delay(attempt)
        sleep(delay)


def _save_mismatch(part, destination):
    """본 파일과 이전 불일치 파일을 보존하며 불일치 파일을 옮긴다."""
    for number in count():
        suffix = ".mismatch" if number == 0 else f".{number}.mismatch"
        mismatch = destination.with_name(f"{destination.name}{suffix}")
        try:
            with mismatch.open("xb"):
                pass
        except FileExistsError:
            continue
        try:
            return part.replace(mismatch)
        except OSError:
            mismatch.unlink(missing_ok=True)
            raise


def _paced_opener():
    """서로 다른 파일과 재시도 요청 사이에 1초 간격을 둔다."""
    last_request = None

    def open_request(request, *, timeout):
        """직전 요청 시작 시각에 맞춰 다음 요청을 보낸다."""
        nonlocal last_request
        if last_request is not None:
            delay = 1 - (time.monotonic() - last_request)
            if delay > 0:
                time.sleep(delay)
        last_request = time.monotonic()
        return urlopen(request, timeout=timeout)

    return open_request


def _previous_http_failures(report_path: Path) -> dict[tuple[str, str], int]:
    """직전 보고서에서 파일과 URL이 같은 영구 HTTP 실패를 찾아 쓴다."""
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    rows = report.get("items") if isinstance(report, dict) else None
    if not isinstance(rows, list):
        return {}

    failures = {}
    for row in rows:
        if not isinstance(row, dict) or row.get("status") not in ("failed", "skipped_failed"):
            continue
        file, url = row.get("file"), row.get("url")
        if not isinstance(file, str) or not isinstance(url, str):
            continue
        status = row.get("http_status")
        if status is None:
            # 이전 버전의 보고서에는 구조화된 HTTP 코드가 없다.
            error = row.get("error")
            if isinstance(error, str) and error.startswith("HTTP "):
                code = error[5:]
                if len(code) == 3 and code.isascii() and code.isdigit():
                    status = int(code)
        if type(status) is int and 300 <= status < 500 and status not in _RETRYABLE_HTTP_STATUS:
            failures[file, url] = status
    return failures


def main(argv=None) -> int:
    """다운로드 계획을 나열하거나 코퍼스를 받아 결과를 기록한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=TIERS, required=True)
    parser.add_argument("--only", choices=("docs", "datasets"))
    parser.add_argument("--list", action="store_true", help="파일과 URL 목록만 출력")
    parser.add_argument("--force", action="store_true", help="캐시가 있어도 다시 요청")
    parser.add_argument("--skip-failed", action="store_true", help="직전 보고서의 영구 HTTP 실패를 건너뜀")
    parser.add_argument("--out", type=Path, default=BENCH_DIR, help="코퍼스 저장 루트")
    args = parser.parse_args(argv)
    manifest = load_manifest()
    rows = []
    opener = _paced_opener()
    report_path = args.out / "fetch_report.json"
    failures = _previous_http_failures(report_path) if args.skip_failed and not args.list else {}

    def process(entry, url):
        """항목 하나를 나열하거나 받아서 상태를 기록한다."""
        path = local_path(entry).relative_to(BENCH_DIR)
        relative_file = path.as_posix()
        if args.list:
            print(f"{relative_file}\t{url}")
            return True

        prior_status = failures.get((relative_file, url))
        if prior_status is not None:
            rows.append({**entry, "file": relative_file, "path": str(args.out / path), "url": url,
                         "status": "skipped_failed", "bytes": 0, "sha256": None, "seconds": 0.0,
                         "error": f"HTTP {prior_status}", "http_status": prior_status})
            return False
        result = fetch_file(
            url, args.out / path, expected_sha256=entry.get("sha256"),
            require_pdf=path.suffix.lower() == ".pdf", force=args.force, opener=opener,
        )
        rows.append({**entry, **result, "file": relative_file})
        return result["status"] in ("ok", "skipped_cached")

    if args.only != "datasets":
        for doc in documents_for_tier(manifest, args.tier):
            process({"id": doc["id"], "sha256": doc["sha256"]}, doc["url"])

    if args.only != "docs" and args.tier != "holdout":
        for dataset in manifest["datasets"]:
            dataset_id = dataset["id"]
            selection = dataset["files"].get(args.tier, [])
            if not selection:
                continue
            always = dataset["files"].get("always", [])
            failed_indexes = set()
            for path in always:
                if not process({"dataset_id": dataset_id, "path": path}, hf_url(dataset, path)):
                    failed_indexes.add(path)

            index_dir = args.out / "datasets" / dataset_id
            required_index = selection.get("index") if isinstance(selection, dict) else None
            if "pdfs/*" in selection:
                required_index = "licenses.csv"
            try:
                if required_index in failed_indexes:
                    raise ValueError(f"필수 인덱스를 받지 못했습니다: {required_index}")
                files = dataset_files(manifest, dataset_id, args.tier, index_dir)
                for path in files:
                    if path not in always:
                        process({"dataset_id": dataset_id, "path": path}, hf_url(dataset, path))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                if args.list and isinstance(exc, FileNotFoundError):
                    print(f"{dataset_id}\t{args.tier} 파일 목록에 로컬 인덱스 필요: {exc}")
                    if isinstance(selection, dict) and "ids" in selection:
                        for entry_id in selection["ids"]:
                            print(f"{dataset_id}\t{entry_id}\t(이미지 경로는 manifest.jsonl 참조)")
                else:
                    if args.list:
                        print(f"{dataset_id}\tfailed\t{exc}")
                    rows.append({
                        "dataset_id": dataset_id, "file": f"datasets/{dataset_id} ({args.tier})",
                        "status": "failed", "bytes": 0, "sha256": None, "seconds": 0, "error": str(exc),
                    })

    if args.list:
        return int(bool(rows))

    print("status\tbytes\tsha256\tseconds\tfile")
    for row in rows:
        print(f"{row['status']}\t{row['bytes']}\t{row['sha256'] or '-'}\t{row['seconds']}\t{row['file']}")
    summary = {
        status: sum(row["status"] == status for row in rows)
        for status in ("ok", "skipped_cached", "failed", "hash_mismatch")
    }
    if args.skip_failed:
        summary["skipped_failed"] = sum(row["status"] == "skipped_failed" for row in rows)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"tier": args.tier, "summary": summary, "items": rows}
    _write_json_atomically(report_path, report, indent=2)
    return int(bool(summary["failed"] or summary["hash_mismatch"] or summary.get("skipped_failed")))


if __name__ == "__main__":
    raise SystemExit(main())

