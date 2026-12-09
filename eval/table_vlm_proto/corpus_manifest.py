"""벤치마크 매니페스트와 티어별 문서·데이터셋 선택."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path, PurePosixPath

import yaml

from eval.table_vlm_proto.common import BENCH_DIR

MANIFEST_PATH = Path(__file__).resolve().parent / "corpus" / "manifest.yaml"
TIERS = ("quick", "standard", "full", "holdout")


def load_manifest(path=None) -> dict:
    """코퍼스 YAML 매니페스트를 읽는다."""
    with Path(path or MANIFEST_PATH).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def documents_for_tier(manifest, tier) -> list[dict]:
    """지정 티어의 문서를 고르고 holdout은 별도로 선택한다."""
    _check_tier(tier)
    return [
        doc for doc in manifest["documents"]
        if tier in doc["tiers"] and ("holdout" in doc["tiers"]) == (tier == "holdout")
    ]


def quick_pages(doc) -> dict[int, list[int]]:
    """Quick의 지정 유형과 1부터 시작하는 쪽 번호를 반환한다."""
    return {int(kind): [int(page) for page in pages] for kind, pages in doc.get("quick_pages", {}).items()}


def pages_for_tier(doc, tier) -> list[int]:
    """티어별 실행 대상 쪽 번호를 정렬하고 중복을 없앤다."""
    _check_tier(tier)
    if tier in ("full", "holdout"):
        return list(range(1, doc["pages"] + 1))

    selected = {page for pages in quick_pages(doc).values() for page in pages}
    if tier == "standard":
        examples = {page for pages in doc.get("page_types", {}).values() for page in pages}
        selected.update(examples or range(1, min(doc["pages"], 25) + 1))
    return sorted(selected)


def dataset_files(manifest, dataset_id, tier, index_dir=None) -> list[str]:
    """로컬 인덱스로 티어별 파일을 결정하고 파일 경로를 반환한다."""
    _check_tier(tier)
    dataset = next((item for item in manifest["datasets"] if item["id"] == dataset_id), None)
    if dataset is None:
        raise ValueError(f"알 수 없는 데이터셋: {dataset_id}")

    files = dataset["files"]
    always = files.get("always", [])
    selection = files.get(tier, [])
    if tier == "holdout" or not selection:
        return []
    directory = Path(index_dir) if index_dir is not None else BENCH_DIR / "datasets" / dataset_id

    if dataset_id == "kdoc_ocrbench_v2" and tier == "standard":
        chosen = _sample_kdoc(directory / selection["index"], selection["sample"])
    elif dataset_id == "kdoc_ocrbench_v2" and "pdfs/*" in selection:
        with (directory / "licenses.csv").open(encoding="utf-8-sig", newline="") as stream:
            chosen = sorted({_kdoc_pdf(row) for row in csv.DictReader(stream)})
    elif dataset_id == "koocr_bench_v2":
        chosen = _select_koocr(directory / selection["index"], selection)
    else:
        chosen = selection
    return list(dict.fromkeys([*always, *chosen]))


def local_path(doc_or_dataset_file) -> Path:
    """문서 dict 또는 데이터셋 {dataset_id, path}·(id, path)의 저장 경로를 반환한다."""
    if isinstance(doc_or_dataset_file, tuple):
        dataset_id, path = doc_or_dataset_file
    elif "dataset_id" in doc_or_dataset_file:
        dataset_id = doc_or_dataset_file["dataset_id"]
        path = doc_or_dataset_file["path"]
    else:
        doc_id = _relative_path(doc_or_dataset_file["id"], single=True)
        return BENCH_DIR / "pdfs" / f"{doc_id}.pdf"
    dataset_id = _relative_path(dataset_id, single=True)
    return BENCH_DIR / "datasets" / str(dataset_id) / _relative_path(path)


def _check_tier(tier):
    """지원하는 티어 이름인지 확인한다."""
    if tier not in TIERS:
        raise ValueError(f"알 수 없는 티어: {tier}")


def _relative_path(value, *, single=False) -> PurePosixPath:
    """인덱스 파일 경로가 코퍼스 디렉터리 안에 남는지 확인한다."""
    path = PurePosixPath(value)
    if (
        not path.parts or path.is_absolute() or any(part.endswith((".", " ")) for part in path.parts)
        or "\\" in value or ":" in value or (single and len(path.parts) != 1)
    ):
        raise ValueError(f"잘못된 코퍼스 상대 경로: {value}")
    return path


def _jsonl(path):
    """UTF-8 JSONL에서 빈 줄을 건너뛰고 레코드를 읽는다."""
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path.name}:{line_number}: JSON 객체가 필요합니다.")
                yield row


def _kdoc_pdf(row) -> str:
    """KDoc 인덱스 행에서 PDF 파일명을 읽어 저장소 경로로 만든다."""
    path = next(
        (row[field] for field in ("pdf", "filename", "file_name", "pdf_path", "path", "file")
         if isinstance(row.get(field), str) and row[field].lower().endswith(".pdf")),
        None,
    )
    if path is None:
        # CSV의 열 이름이 달라도 PDF 이름이 든 값을 확인한다.
        path = next((value for value in row.values() if isinstance(value, str) and value.lower().endswith(".pdf")), None)
    if path is None:
        raise ValueError("KDoc 인덱스 행에 PDF 파일명이 없습니다.")
    path = _relative_path(path)
    return str(path if path.parts[0] == "pdfs" else PurePosixPath("pdfs") / path)


def _evenly_spaced(items, count):
    """정렬된 목록에서 양 끝을 포함해 균등한 간격으로 고른다."""
    count = min(count, len(items))
    if count == 0:
        return []
    if count == 1:
        return [items[len(items) // 2]]
    return [items[i * (len(items) - 1) // (count - 1)] for i in range(count)]


def _sample_kdoc(index, count) -> list[str]:
    """카테고리별 비례 할당 후 파일 이름순으로 PDF를 고른다."""
    categories = {}
    for row in _jsonl(index):
        pdf = _kdoc_pdf(row)
        category = row.get("category")
        if not isinstance(category, str) or not category:
            raise ValueError(f"KDoc 카테고리가 없습니다: {pdf}")
        if categories.setdefault(pdf, category) != category:
            raise ValueError(f"KDoc 카테고리가 서로 다릅니다: {pdf}")

    if not categories:
        return []
    groups = defaultdict(list)
    for path, category in categories.items():
        groups[category].append(path)

    total = len(categories)
    count = min(count, total)
    quotas = {category: divmod(count * len(paths), total) for category, paths in groups.items()}
    remaining = count - sum(floor for floor, _ in quotas.values())
    ranked = sorted(quotas, key=lambda category: (-quotas[category][1], category))
    extra = set(ranked[:remaining])
    return [
        path
        for category in sorted(groups)
        for path in _evenly_spaced(sorted(groups[category]), quotas[category][0] + (category in extra))
    ]


def _select_koocr(index, selection) -> list[str]:
    """KoOCR manifest의 id, 슬라이스, 정답 유형으로 이미지 경로를 고른다."""
    rows = {row["id"]: row for row in _jsonl(index)}
    if selection.get("all_images"):
        return [rows[entry_id]["image"] for entry_id in sorted(rows)]
    if "ids" in selection:
        missing = [entry_id for entry_id in selection["ids"] if entry_id not in rows]
        if missing:
            raise ValueError(f"KoOCR manifest에 없는 Quick id: {', '.join(missing)}")
        return [rows[entry_id]["image"] for entry_id in selection["ids"]]

    groups = {name: [] for name in selection["slices"]}
    for entry_id, row in sorted(rows.items()):
        slice_name = row.get("slice", entry_id.split("/", 1)[0])
        truth = row.get("truth")
        truth_type = row.get("truth_type") or (truth.get("type") if isinstance(truth, dict) else truth)
        if slice_name in groups and truth_type == selection["truth_type"]:
            groups[slice_name].append(row["image"])
    return [
        path for slice_name in selection["slices"]
        for path in _evenly_spaced(groups[slice_name], selection["per_slice"])
    ]

