# 평가 전용 문서 4종 (U2, U3, U7, U8)

이 팩에는 `docs.json`과 이 안내만 둔다. **`labels/`를 만들거나 정답을 추가하지 않는다.**
학습이나 규칙 조정에 사용하지 않는다. 추론은 로컬에서만 한다.

`docs.json`의 `source_url`은 게시물, `url`은 공개 PDF 주소다. 각 PDF를 이 폴더 기준으로
`file`에 적힌 위치에 저장한다. 파일명은 원본의 H 번호를 유지하고 문서 키는 U 번호를 쓴다.
PDF는 저장소에 올리지 않는다.

```bash
python eval/run_eval.py --pack eval/packs/heldout_u2_u8 check
python eval/run_eval.py --pack eval/packs/heldout_u2_u8 --extractor pymupdf --run-id heldout tables --arm ours
python eval/score.py all eval/runs/heldout --pack eval/packs/heldout_u2_u8
```

4개 파일의 SHA-256을 확인한 후 실행한다. 위 예시는 평문 기준선이다. 기존 로컬 추출 결과를 쓰려면
해당 자료함에 맞는 `--extractor`를 지정한다. `visual_type_pages`와 `scan_pages`에서 중복을 뺀 19쪽의
블록 생성률과 실패율만 확인한다. 키워드와 개체명은 채점하지 않는다.
