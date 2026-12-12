import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quality_audit import adjudicate, anchor, audit, consensus, normalize, rates, structure


class AuditTest(unittest.TestCase):
    def test_multiset_and_wrong_page(self):
        gold = [dict(doc="A", page=i, columns=[["2025"]], rows=[[["합계"], "5"]]) for i in (1, 2)]
        c = dict(page=1, row=["합 계"], col=["2025"], value="5")
        result, errors = structure(gold, [dict(doc="A", cells=[c, c, dict(c, row=["다른 행"])])])
        self.assertEqual(result["total"], rates(1, 2, 1))
        self.assertEqual(len(errors), 3)
        self.assertIsNone(rates(0, 0, 0)["f1"])

    def test_missing_document_and_bad_labels(self):
        gold = [dict(doc="A", page=1, columns=[["값"]], rows=[[["행"], "5"]])]
        with self.assertRaises(ValueError):
            structure(gold, [dict(doc="B", cells=[])])
        with self.assertRaises(ValueError):
            structure([dict(gold[0], columns=[])], [])

    def test_boundaries_and_version(self):
        def locate(quote, source, **kw):
            citation = dict(page=1, quote=quote, document_version="v")
            return anchor({**citation, **kw}, "A", ["A"], {"A": "v"}, {("A", 1): normalize(source)})
        self.assertEqual(locate("2,638", "2,607 2,638"), "located")
        for q, s in [("2,638", "12,638"), ("638", "2,638"), ("25", "1.25"),
                     ("263831", "2638 31"), ("26", "26.3")]:
            self.assertEqual(locate(q, s), "not_located")
        self.assertEqual(locate("A", "A", document_version="x"), "wrong_document")
        self.assertEqual(locate("A", "A", page=0), "wrong_page")
        self.assertEqual(locate(" ", "A"), "empty")

    def test_link_counts_are_not_source_counts(self):
        answer = dict(citations=[dict(n=1, document_id="d", document_version="v", page=1, quote="본문")],
                      blocks=[dict(segments=[dict(text="A", cite=[1]), dict(text="B", cite=[1])])])
        run = dict(qid="q", repeat=1, documents={"d": "D"}, result=dict(answer=answer))
        stats, review = audit([run, dict(run, repeat=2)], {"q": dict(task="T", question="?", doc_ids=["D"])},
                              {"D": "v"}, {("D", 1): "본문"})
        self.assertEqual(stats["total"]["citations"], 2)
        self.assertEqual(stats["total"]["pairs"], 4)
        labels = [dict(id=r["id"], reason="검수", verdict=v)
                  for r, v in zip(review, ["supports", "insufficient"])]
        self.assertIsNone(adjudicate(review, labels[:1])["accuracy"])
        self.assertEqual(adjudicate(review, labels)["accuracy"], .5)
        with self.assertRaises(ValueError):
            adjudicate(review, labels * 2)
        other = [labels[0], dict(labels[1], verdict="supports")]
        agreed, pending = consensus(review, labels, other)
        self.assertEqual(len(pending), 1)
        self.assertIsNone(adjudicate(review, agreed)["accuracy"])
        self.assertEqual(adjudicate(review, consensus(review, labels, labels)[0])["accuracy"], .5)
