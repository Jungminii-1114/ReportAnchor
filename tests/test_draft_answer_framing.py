"""N-04 keeps the source's framing in both initial and revised answers."""

import unittest

from rag.nodes.draft_answer import DraftAnswerNode


class DraftAnswerFramingTests(unittest.TestCase):
    def test_system_prompt_preserves_source_framing(self):
        node = DraftAnswerNode("test-model", "http://localhost:11434")
        for targets in (None, []):
            with self.subTest(revision=targets is not None):
                prompt = node._build_prompt("어떤 상황인가요?", [{"chunk_id": "c1"}], targets)
                system = prompt.split("\n[입력 자료]\n", 1)[0]
                for framing in ("hypothetical scenario", "sample problem", "example", "conditional assumption"):
                    self.assertIn(framing, system)
                self.assertIn("state that framing instead of presenting it as an unconditional fact", system)
