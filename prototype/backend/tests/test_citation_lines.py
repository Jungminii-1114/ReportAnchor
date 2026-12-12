from reportanchor.public_view import _whole_lines


def lines(*texts):
    return [{"block_id": str(i)} for i in range(len(texts))], {str(i): text for i, text in enumerate(texts)}


def test_cut_citation_is_joined_with_its_neighbour_lines():
    refs, texts = lines("설립근거", "(과학기술기본법 ", "제20조)", "ㅇ 데이터 수집(25만 건) 및", "플랫폼 구축", "- 다른 항목")
    assert _whole_lines(["2"], refs, texts) == ["1", "2"]
    assert _whole_lines(["3"], refs, texts) == ["3", "4"]


def test_complete_citation_is_left_alone():
    refs, texts = lines("앞 문장이다.", "출연금 2,607 2,638", "수탁사업 1,865 1,889")
    assert _whole_lines(["1"], refs, texts) == ["1"]
