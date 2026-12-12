# 공개 문서 6종 평가 (H1-H6)

가이드라인, 실태조사, 제안요청서, 통계, 인포그래픽, 스캔 자료를 포함한다.
질문 37개, 주장 20개, 표 셀 24개가 있다. 질문의 `needs_review` 표시는 원본 그대로 두었다.
결과를 발표하기 전에 라벨을 원문과 대조한다.

저장소 루트에서 아래 PowerShell 명령으로 각 문서의 공개 `url`을 `file` 위치에 내려받는다.
브라우저로 직접 받아도 된다. PDF는 저장소에 올리지 않는다.

```powershell
$pack = "eval/packs/diverse_h1_h6"
$docs = Get-Content -Raw -Encoding UTF8 "$pack/docs.json" | ConvertFrom-Json
New-Item -ItemType Directory -Force -Path "$pack/pdfs"
foreach ($item in $docs.PSObject.Properties) {
    if ($item.Name.StartsWith("_")) { continue }
    $doc = $item.Value
    $file = Join-Path $pack $doc.file
    if (-not (Test-Path -LiteralPath $file)) {
        Invoke-WebRequest -Uri $doc.url -OutFile $file
    }
}
python eval/run_eval.py --pack eval/packs/diverse_h1_h6 check
```

6개를 모두 확인한 뒤 실행한다. SHA-256이 다르면 `docs.json`을 바꾸지 말고 내려받은 파일을 확인한다.
아래는 평문 기준선이다. 표 구조를 평가할 때는 두 실행에 같은 표 추출기와 새 실행 이름을 쓴다.

```bash
python eval/run_eval.py --pack eval/packs/diverse_h1_h6 --extractor pymupdf --run-id diverse tables --arm ours
python eval/run_eval.py --pack eval/packs/diverse_h1_h6 --extractor pymupdf --run-id diverse retrieval
python eval/score.py all eval/runs/diverse --pack eval/packs/diverse_h1_h6
```

그림 라벨은 포함하지 않는다. [평가 안내](../../README.md)의 형식에 맞춰 별도 파일을 `--figures`로 지정할 수 있다.
