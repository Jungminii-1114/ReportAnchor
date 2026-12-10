"""table-figure-v1 검증기.

jsonschema 패키지 없이 쓰려고, 이 스키마가 쓰는 JSON Schema 부분집합
(type, enum, required, properties, additionalProperties=false, items, minItems,
maxItems, minimum, anyOf, $ref '#/$defs/...')만 구현한다. 구조 검증 뒤에
스키마로 표현하기 어려운 의미 규칙(격자 겹침, 머리글 ID 존재, bbox 유무 규칙,
관찰값 origin 규칙)을 따로 검사한다.
"""
from __future__ import annotations

import json
from functools import lru_cache

from .common import PACKAGE_DIR

SCHEMA_PATH = PACKAGE_DIR / "schema" / "table_figure_v1.json"
_TYPES = {
    "object": dict, "array": list, "string": str, "boolean": bool, "null": type(None),
}


@lru_cache(maxsize=1)
def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _type_ok(value, name: str) -> bool:
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, _TYPES[name])


def _check(value, schema: dict, root: dict, path: str, errors: list[str]) -> None:
    if "$ref" in schema:
        name = schema["$ref"].split("/")[-1]
        _check(value, root["$defs"][name], root, path, errors)
        return
    if "anyOf" in schema:
        for option in schema["anyOf"]:
            trial: list[str] = []
            _check(value, option, root, path, trial)
            if not trial:
                return
        errors.append(f"{path}: anyOf 조건을 하나도 만족하지 않음")
        return
    if "type" in schema:
        names = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_type_ok(value, n) for n in names):
            errors.append(f"{path}: 형식 {names} 아님 ({type(value).__name__})")
            return
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: 허용값 {schema['enum']} 아님 ({value!r})")
    if "minimum" in schema and isinstance(value, (int, float)) and value < schema["minimum"]:
        errors.append(f"{path}: 최솟값 {schema['minimum']} 미만")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: 필수 키 '{key}' 없음")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in props:
                    errors.append(f"{path}: 허용되지 않은 키 '{key}'")
        for key, sub in props.items():
            if key in value:
                _check(value[key], sub, root, f"{path}.{key}", errors)
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: 항목 수 {schema['minItems']} 미만")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: 항목 수 {schema['maxItems']} 초과")
        if "items" in schema:
            for i, item in enumerate(value):
                _check(item, schema["items"], root, f"{path}[{i}]", errors)


def structural_errors(doc: dict) -> list[str]:
    errors: list[str] = []
    schema = load_schema()
    _check(doc, schema, schema, "$", errors)
    return errors


def semantic_errors(doc: dict) -> list[str]:
    errors: list[str] = []
    ids: set[str] = set()
    for t in doc.get("tables", []):
        tid = t.get("table_id")
        if tid in ids:
            errors.append(f"{tid}: table_id 중복")
        ids.add(tid)
        cells = t.get("cells", [])
        cell_ids = {c["cell_id"] for c in cells}
        if len(cell_ids) != len(cells):
            errors.append(f"{tid}: cell_id 중복")
        slots: dict[tuple, str] = {}
        word_owner: dict[str, str] = {}
        for c in cells:
            r0, c0, rs, cs = c["row"], c["col"], c["row_span"], c["col_span"]
            if r0 + rs > t["num_rows"] or c0 + cs > t["num_cols"]:
                errors.append(f"{c['cell_id']}: 격자 범위 밖")
            for r in range(r0, r0 + rs):
                for k in range(c0, c0 + cs):
                    if (r, k) in slots:
                        errors.append(f"{c['cell_id']}: 칸 ({r},{k})이 {slots[(r, k)]}와 겹침")
                    slots[(r, k)] = c["cell_id"]
            for ref in c["header_cell_ids"]["row"] + c["header_cell_ids"]["col"]:
                if ref not in cell_ids:
                    errors.append(f"{c['cell_id']}: 없는 머리글 ID {ref}")
            for wid in c["word_ids"]:
                if wid in word_owner:
                    errors.append(f"{c['cell_id']}: 단어 {wid}가 {word_owner[wid]}에도 쓰임")
                word_owner[wid] = c["cell_id"]
            if t["source_path"] != "image_model":
                if c["bbox"] is None and c["text"].strip():
                    errors.append(f"{c['cell_id']}: PDF 글자 경로인데 bbox 없음")
                if c["text"].strip() and not c["word_ids"]:
                    errors.append(f"{c['cell_id']}: PDF 글자 경로인데 word_ids 없음")
            elif c["word_ids"]:
                errors.append(f"{c['cell_id']}: 이미지 경로 셀에 PDF word_ids가 있음")
        if t["source_path"] == "image_model" and t["review"]["status"] == "ok":
            errors.append(f"{tid}: 이미지 경로 표는 원문 확인 표시가 필요함")
    for f in doc.get("figures", []):
        fid = f.get("figure_id")
        if fid in ids:
            errors.append(f"{fid}: figure_id 중복")
        ids.add(fid)
        for i, o in enumerate(f.get("observations", [])):
            if o["kind"] == "data_label" and o["origin"] != "printed_label":
                errors.append(f"{fid}.observations[{i}]: data_label은 printed_label이어야 함")
            if o["kind"] == "estimated_value" and o["origin"] != "axis_estimate":
                errors.append(f"{fid}.observations[{i}]: estimated_value는 axis_estimate여야 함")
    return errors


def validate(doc: dict) -> list[str]:
    errs = structural_errors(doc)
    return errs if errs else semantic_errors(doc)


def assert_valid(doc: dict) -> None:
    errs = validate(doc)
    if errs:
        raise ValueError("table-figure-v1 검증 실패:\n" + "\n".join(errs[:30]))
