"""실제 요청의 영어 지시문과 원문 데이터 및 응답 스키마를 확인한다."""
import base64
import json
import unicodedata

import pytest

from eval.table_vlm_proto import figures, kdtc, path_b, repair_structure, runner
from eval.table_vlm_proto.common import Word
from eval.table_vlm_proto.figures import VlmFigureAnalyzer
from eval.table_vlm_proto.path_b import VlmImageTableReader
from eval.table_vlm_proto.vlm_client import MockVlmClient


_BBOX = [0, 0, 100, 100]


def _assert_english(prompt: str, *, examples: tuple[str, ...] = ()) -> None:
    for example in examples:
        assert example in prompt
        prompt = prompt.replace(example, "")
    unexpected = {char for char in prompt if "HANGUL" in unicodedata.name(char, "")}
    assert not unexpected, f"Unexpected Hangul in VLM instructions: {sorted(unexpected)}"


def _response_example(prompt: str) -> dict:
    return json.loads(prompt[prompt.index("{"):])


def test_kdtc_prompt_preserves_question_and_options():
    client = MockVlmClient({"chart_qa": lambda request: {"answer": "B"}})
    item = {
        "index": "1", "category": "chart", "answer": "B",
        "image": base64.b64encode(b"image").decode("ascii"),
        "question": "어느 항목의 값이 １,２００인가요?",
        "A": "국내  매출", "B": "해외 매출", "C": "기타 매출", "D": "합계",
    }
    kdtc.ask(client, item)

    request, = client.requests
    assert request.prompt == kdtc.PROMPT.format(q=item["question"], **item)
    intro, question, option_a, option_b, option_c, option_d, response = request.prompt.splitlines()
    assert question == f"Question: {item['question']}"
    assert (option_a, option_b, option_c, option_d) == tuple(f"{key}. {item[key]}" for key in "ABCD")
    _assert_english(f"{intro}\n{response}")
    assert "using only the image" in intro
    assert "Choose exactly one option (A, B, C, or D)" in intro
    assert response.startswith("Return only a JSON object")
    assert _response_example(response) == {"answer": "A|B|C|D"}
    assert request.required_keys == ()


def test_repair_prompt_only_assigns_existing_word_ids():
    cell = {"row": 0, "col": 0, "row_span": 1, "col_span": 1, "words": ["w1"], "header": True}
    client = MockVlmClient({"repair_structure": lambda request: {
        "num_rows": 1, "num_cols": 1, "cells": [cell],
        "title_words": [], "unit_words": [], "outside_words": [],
    }})
    region = {
        "bbox": _BBOX, "num_rows": 1, "num_cols": 1,
        "cells": [{"row": 0, "col": 0, "row_span": 1, "col_span": 1, "text": "분기  실적"}],
    }
    word = Word("p0001_w0000", 1, "△１,２００억원", (10, 10, 30, 20), (0, 0))
    repair_structure.repair_table(client, image=b"image", region_table=region, region_words=[word],
                                  table_id="p0001_t01", page=1)

    request, = client.requests
    prompt, grid_header, grid, gap, words_header, words = request.prompt.rsplit("\n", 5)
    assert request.prompt == repair_structure.PROMPT + grid + repair_structure._WORD_LIST_PROMPT + words
    assert (grid_header, gap) == ("Docling grid (may be wrong)", "")
    assert words_header.startswith("Word list (ID, text,")
    _assert_english("\n".join((prompt, grid_header, words_header)))
    assert "Determine only the structure" in prompt
    assert "Use only the given word IDs. Do not write new text." in prompt
    assert "Use each word ID exactly once across cells, title_words, unit_words, and outside_words." in prompt
    assert "Infer num_rows and num_cols from the image and word coordinates." in prompt
    schema = _response_example(prompt.replace("<integer>", '"<integer>"'))
    assert set(schema) == {"num_rows", "num_cols", "cells", "title_words", "unit_words", "outside_words"}
    assert schema["num_rows"] == schema["num_cols"] == "<integer>"
    assert set(schema["cells"][0]) == {"row", "col", "row_span", "col_span", "words", "header"}
    assert request.required_keys == ()
    assert json.loads(grid)["cells"][0]["text"] == "분기  실적"
    assert json.loads(words) == [{"id": "w1", "text": word.text, "box": [100, 100, 300, 200]}]


def test_image_table_prompt_uses_image_text_verbatim_with_reference_context():
    client = MockVlmClient({"image_table": lambda request: {"html": "<table></table>"}})
    context = {"section": "연간  실적", "value": "△１,２００"}
    VlmImageTableReader(client).read(b"image", table_id="p0001_t01", page=1, bbox=_BBOX, context=context)

    request, = client.requests
    prompt, context_header, data = request.prompt.rsplit("\n", 2)
    assert request.prompt == path_b._PROMPT + path_b._CONTEXT_PROMPT + data
    _assert_english(f"{prompt}\n{context_header}", examples=("(단위: 억원)",))
    assert "Copy all printed text verbatim, including Korean text and numbers." in prompt
    assert "Do not translate, normalize, or invent characters." in prompt
    assert "Context below is reference data (JSON)." in context_header
    assert "The image is the only source of table text." in context_header
    assert set(_response_example(prompt)) == {"title", "unit", "html", "issues"}
    assert request.required_keys == ("html",)
    assert json.loads(data) == context


def test_figure_prompts_separate_printed_labels_estimates_and_description():
    client = MockVlmClient({
        "figure_observations": lambda request: {"kind": "bar_chart"},
        "figure_description": lambda request: {"description": "매출을 비교한다. 두 번째 막대가 더 높다."},
    })
    caption = {"text": "그림 1 분기  실적"}
    terms = ["매출", "△１,２００", "※", "잠정"]
    VlmFigureAnalyzer(client).analyze(b"image", figure_id="p0001_f01", page=1, bbox=_BBOX,
                                     kind_hint="bar_chart", caption=caption,
                                     pdf_words=[{"text": term} for term in terms])

    observations, description = client.requests
    obs_prompt, obs_context_header, obs_context, words_header, words = observations.prompt.rsplit("\n", 4)
    desc_prompt, desc_context_header, desc_context = description.prompt.rsplit("\n", 2)
    assert observations.prompt == (
        figures._OBSERVATIONS_PROMPT + figures._CONTEXT_PROMPT + obs_context + figures._PDF_WORDS_PROMPT + words
    )
    assert description.prompt == figures._DESCRIPTION_PROMPT + figures._CONTEXT_PROMPT + desc_context
    assert obs_context_header == desc_context_header == "Reference kind and caption (JSON)"
    assert words_header == "Reference PDF words (JSON)"
    assert words_header not in description.prompt
    _assert_english("\n".join((obs_prompt, obs_context_header, words_header)), examples=("※", "자료:", "주:"))
    _assert_english(f"{desc_prompt}\n{desc_context_header}")
    assert json.loads(obs_context) == json.loads(desc_context) == {"kind_hint": "bar_chart", "caption": caption}
    assert json.loads(words) == terms

    assert "Copy all printed text verbatim, including Korean text and numbers." in obs_prompt
    assert "Do not translate, normalize, or invent characters." in obs_prompt
    assert "Use data_labels only for numbers actually printed as data labels on the figure." in obs_prompt
    assert "Check each legend series separately for printed numeric labels." in obs_prompt
    assert "Axis tick numbers are not data_labels." in obs_prompt
    assert "If reading a value from the axis is unavoidable, put it only in estimated_values." in obs_prompt
    assert "Write description in Korean (2-3 sentences for search indexing)." in desc_prompt
    assert "Use only numbers printed on the figure. Never state axis estimates as exact values." in desc_prompt
    schema = _response_example(obs_prompt)
    assert set(schema) == {
        "kind", "title", "axis_titles", "units", "legend", "categories",
        "data_labels", "estimated_values", "notes", "nodes", "edges", "events",
    }
    assert set(schema["data_labels"][0]) == set(schema["estimated_values"][0]) == {"series", "category", "value"}
    assert set(schema["edges"][0]) == {"from", "to"}
    assert set(schema["events"][0]) == {"date", "text"}
    assert _response_example(desc_prompt) == {"description": "<2-3 Korean sentences>"}
    assert observations.required_keys == ("kind",)
    assert description.required_keys == ("description",)


@pytest.mark.parametrize(
    ("module", "name"),
    [
        pytest.param(module, name, id=f"{module.__name__.rsplit('.', 1)[-1]}.{name}")
        for module in (kdtc, repair_structure, path_b, figures)
        for name in vars(module)
        if name.endswith("PROMPT")
    ],
)
def test_resume_refuses_a_change_to_each_prompt_constant(module, name, tmp_path, monkeypatch, capsys):
    def make_plan(_args, selection, settings, layers):
        return {
            "version": runner.PLAN_VERSION, "started": "2026-01-01", "documents": [],
            "selection": selection, "settings": settings, "layers": layers,
            "kdoc": None, "koocr": None, "kdtc": None, "synth": None, "kopub": None,
        }

    monkeypatch.setattr(runner, "_make_run_plan", make_plan)
    args = ["--mock-vlm", "--layers", "1", "--out", str(tmp_path)]
    assert runner.main(args) == 0

    monkeypatch.setattr(module, name, getattr(module, name) + "\nRevised instruction.")
    with pytest.raises(SystemExit) as error:
        runner.main(args)
    assert error.value.code == 2
    assert "VLM 프롬프트" in capsys.readouterr().err
