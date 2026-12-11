"""Classify source regions and pixel-derived content by extraction provenance."""
from collections.abc import Iterable, Mapping

from rag.contracts import is_search_only, is_table_figure_layer


IMAGE_READ_METHODS = frozenset({
    "ocr", "docling", "docling_native_or_easyocr", "selection_and_supplement",
    "docling_table", "vlm_table", "table_figure:image_model",
})
VISUAL_BLOCK_KINDS = frozenset({"table", "figure", "table_title", "table_unit"})


def is_image_read(row: dict) -> bool:
    method = row.get("extraction_method") or ""
    if method in IMAGE_READ_METHODS or row.get("text_origin") == "ocr":
        return True

    if method.startswith("table_figure:") and "image_model" in method:
        return True
    if any(metadata.get("source_path") == "image_model" for metadata in (
        row, row.get("table_context") or {}, row.get("figure_context") or {},
    )):
        return True
    # The table-figure dataset only emits figure chunks for image-model figures.
    if is_table_figure_layer(row) and row.get("figure_context"):
        return True

    # NW blocks retain the bridge provenance even when a new extraction method is added.
    return (bool(row.get("source_record_ref"))
            and method not in ("", "pymupdf", "native_text"))


def visual_flags(chunk: dict, blocks: Mapping[str, dict], block_ids: Iterable[str] | None = None) -> dict[str, bool]:
    if block_ids is None:
        block_ids = chunk.get("source_block_ids") or (span["block_id"] for span in chunk.get("source_spans", ()))
    cited_blocks = [blocks[block_id] for block_id in block_ids if block_id in blocks]
    image_reading = is_image_read(chunk) or any(is_image_read(block) for block in cited_blocks)
    visual_region = bool(image_reading or chunk.get("table_context") or is_table_figure_layer(chunk)
                         or is_search_only(chunk) or any(
                             block.get("kind") in VISUAL_BLOCK_KINDS or is_search_only(block)
                             for block in cited_blocks))
    return dict(visual_region=visual_region, image_reading=image_reading)
