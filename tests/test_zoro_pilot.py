import base64
import hashlib
import io
import pymupdf
import json
from unittest import TestCase
from unittest.mock import Mock

from rag.llm.zoro import Choice, ZoroClient, ZoroError
from vlm.reportanchor_pipeline.zoro_shadow import evaluate, render_replay
import tempfile
from pathlib import Path


PNG = b"\x89PNG\r\n\x1a\nexample"
FLAG = "table_source_cell_boundary_requires_review"


class TestZoroClient(TestCase):
    def test_typed_request_and_malformed_selection(self):
        client = ZoroClient("http://127.0.0.1:30001", "zoro", "fixture")
        client.opener = Mock()
        reply = {"model": "zoro", "answers": {"next_action": {
            "type": "choice", "choice": "manual", "probabilities": {"manual": 0.8, "retry": 0.2}
        }}}
        client.opener.open.return_value = io.BytesIO(json.dumps(reply).encode())
        assert client.choose({"area": "table"}, "pick", {"manual": "A", "retry": "B"}, image=PNG).action == "manual"
        request = client.opener.open.call_args.args[0]
        assert request.full_url.endswith("/v1/systemone")
        body = json.loads(request.data)
        assert body["reasoning"] is False
        assert base64.b64decode(body["images"][0].split(",", 1)[1]) == PNG
        assert body["max_image_pixels"] == 896 * 896

        reply["usage"] = {"input_tokens": 7550, "output_tokens": 1}
        client.opener.open.return_value = io.BytesIO(json.dumps(reply).encode())
        choice = client.choose({}, "pick", {"manual": "A", "retry": "B"})
        assert choice.input_tokens == 7550 and choice.state_near_limit
        del reply["usage"]

        reply["answers"]["next_action"]["choice"] = "approve"
        client.opener.open.return_value = io.BytesIO(json.dumps(reply).encode())
        with self.assertRaisesRegex(ZoroError, "invalid_response"):
            client.choose({}, "pick", {"manual": "A", "retry": "B"})
        with self.assertRaises(ValueError):
            ZoroClient("https://example.com:30001", "zoro", "fixture")


class TestVlmShadow(TestCase):
    def test_only_flagged_tables_use_the_model_and_no_source_output_is_changed(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pdf = output / "test.pdf"
            with pymupdf.open() as document:
                for _ in range(109):
                    document.new_page()
                document.save(pdf)
            version = hashlib.sha256(pdf.read_bytes()).hexdigest()
            (output / "crop.png").write_bytes(PNG)
            region = {"kind": "table", "region_id": "table-1", "crop_path": "crop.png",
                      "crop_sha256": hashlib.sha256(PNG).hexdigest(), "input_bbox": [30, 30, 120, 110], "target_bbox": [30, 35, 120, 100], "ocr": {"text": "unpublished payload"},
                      "vlm": {"quality_audit": {"version": "audit-v1", "flags": [{"code": FLAG}]}}}
            native = {**region, "region_id": "native", "vlm": {"quality_audit": {"flags": []}}}
            stale = {**region, "region_id": "stale", "crop_sha256": "changed"}
            source = output / "document_result.json"
            raw = json.dumps({"document": {"sha256": version},
                              "pages": [{"pdf_page": 109, "page_size": [595, 842], "selection": {"regions": [region, native, stale]}}]})
            source.write_text(raw)
            selected = output / "rag_selected.jsonl"
            selected.write_text("unchanged\n")
            client = Mock(model="zoro", revision="fixture")
            client.choose.return_value = Choice("retry_expanded_crop", {"retry_expanded_crop": 1})

            with self.assertRaises(ValueError):
                evaluate(pdf, output, "wrong-version", client)
            client.choose.assert_not_called()
            result = evaluate(pdf, output, version, client)
            assert result["calls"] == 1
            assert result["regions"][0]["proposed_bbox_pdf_pt"] == (12, 12, 138, 128)
            assert render_replay(pdf, output / "replay", result) == 1
            assert len(list((output / "replay").glob("*.png"))) == 1
            assert [record["status"] for record in result["regions"]] == ["scored", "skipped"]
            assert result["regions"][1]["action"] == "manual_review"
            assert source.read_text() == raw
            assert selected.read_text() == "unchanged\n"
            assert "unpublished payload" not in (output / "zoro_shadow.json").read_text()
            assert evaluate(pdf, output, version, client)["calls"] == 0
            client.choose.assert_called_once()

    def test_state_cut_by_the_server_is_not_an_evaluation_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pdf = output / "test.pdf"
            with pymupdf.open() as document:
                document.new_page()
                document.save(pdf)
            version = hashlib.sha256(pdf.read_bytes()).hexdigest()
            (output / "crop.png").write_bytes(PNG)
            region = {"kind": "table", "region_id": "table-1", "crop_path": "crop.png",
                      "crop_sha256": hashlib.sha256(PNG).hexdigest(), "input_bbox": [30, 30, 120, 110],
                      "vlm": {"quality_audit": {"version": "audit-v1", "flags": [{"code": FLAG}]}}}
            (output / "document_result.json").write_text(json.dumps({"document": {"sha256": version}, "pages": [
                {"pdf_page": 1, "page_size": [595, 842], "selection": {"regions": [region]}}]}))
            client = Mock(model="zoro", revision="fixture", max_image_pixels=896 * 896)
            client.choose.return_value = Choice("retry_expanded_crop", {"retry_expanded_crop": 1}, 7552)
            record, = evaluate(pdf, output, version, client)["regions"]
            assert record["status"] == "state_truncated" and record["action"] == "manual_review"
            assert "proposed_bbox_pdf_pt" not in record and record["input_tokens"] == 7552
            assert record["max_image_pixels"] == 896 * 896
            assert evaluate(pdf, output, version, client)["calls"] == 1  # 잘린 기록은 재사용하지 않는다
