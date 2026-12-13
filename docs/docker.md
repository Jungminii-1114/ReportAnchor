# Docker로 ReportAnchor 실행하기

Docker Compose v2 이상에서 저장소 루트로 이동해 실행합니다.

```sh
docker compose up --build
```

브라우저에서 [ReportAnchor](http://127.0.0.1:8765)를 엽니다. [상태 확인](http://127.0.0.1:8765/api/health)에서 `ok`가 `true`이면 서버가 준비된 상태입니다. 기본값은 로컬 접속만 허용하고 Cloud를 끈 BM25 검색입니다. 모델 없이도 PDF를 올리고 검색할 수 있습니다.

포트를 바꾸려면 루트 `.env`에 `REPORTANCHOR_PORT=8876`처럼 지정합니다. Compose는 기존 `.env`도 읽으므로 로컬 전용으로 쓸 때는 `REPORTANCHOR_ALLOW_CLOUD=0`을 확인하세요. 설정을 바꾼 뒤에는 `docker compose up -d`로 다시 적용합니다.

## 답변용 Ollama 연결

- **호스트에서 실행 중인 Ollama**의 기본 허용 주소는 `http://host.docker.internal:11434`입니다. 호스트의 Ollama가 Docker 게이트웨이에서 오는 연결을 받을 수 있어야 합니다. Linux에서는 수신 주소와 방화벽을 확인하고 외부에 포트를 공개하지 마세요.
- **Compose에서 함께 실행**하려면 루트 `.env`에 아래 두 줄을 설정하고 `docker compose --profile with-ollama up -d --build`를 실행합니다. 이후에도 같은 프로필을 사용합니다.

```dotenv
REPORTANCHOR_ALLOWED_OLLAMA_HOSTS=http://ollama:11434
REPORTANCHOR_EMBED_BASE_URL=http://ollama:11434
```

새 Ollama 볼륨은 비어 있습니다. 인터넷을 사용할 수 있을 때 `docker compose --profile with-ollama exec ollama ollama pull qwen3:8b`처럼 필요한 모델을 미리 받아 두세요. 모델은 `ollama_data`에 유지됩니다.

허용 주소를 바꿔도 답변 서버는 자동으로 선택되지 않습니다. 다음 예시처럼 API로 주소와 설치한 모델을 저장합니다. 호스트 Ollama를 쓰면 `base_url`을 `http://host.docker.internal:11434`로 바꾸세요.

```sh
curl -X POST http://127.0.0.1:8765/api/model -H "Content-Type: application/json" -d '{"provider":"local","base_url":"http://ollama:11434","model":"qwen3:8b"}'
```

## 하이브리드 검색

같은 Ollama에 `bge-m3:latest`를 설치하고 루트 `.env`에 아래 설정을 추가한 뒤 Compose를 다시 실행합니다. 호스트 Ollama를 쓰면 `REPORTANCHOR_EMBED_BASE_URL`의 기본값이 호스트 주소입니다.

```dotenv
REPORTANCHOR_RETRIEVAL_MODE=hybrid
REPORTANCHOR_EMBED_MODEL=bge-m3:latest
REPORTANCHOR_EMBED_ALLOW_NONLOCAL=1
```

컨테이너 밖의 사설망 주소로 문서와 질문을 보내 임베딩하므로 신뢰하는 서버에만 허용하세요. 주소 검증에 실패하면 BM25로 전환되며 `/api/health`에 `retrieval_fallback_reason`이 표시됩니다. 기본 검색으로 돌아가려면 위 세 줄을 지웁니다.

## 데이터 백업과 복원

`reportanchor_data` 볼륨의 `/data`에는 원본 PDF, 대화 DB와 색인이 들어 있습니다. 작업을 마친 뒤 앱을 멈추고 저장소 밖에 백업합니다. 아래 명령은 백업 폴더에 쓰기 위해 일회성 컨테이너만 root로 실행합니다. 기존 백업이 있으면 파일명을 바꾸고 보관 권한을 제한하세요.

```sh
docker compose stop reportanchor
docker compose run --rm --no-deps --user root -v "../reportanchor-backups:/backup" reportanchor tar -czf /backup/reportanchor.tar.gz -C /data .
docker compose start reportanchor
```

복원할 때는 기존 데이터를 덮어쓰지 않도록 새 Compose 프로젝트 이름과 빈 볼륨을 사용합니다. 신뢰하는 백업만 복원하고, 같은 포트를 쓰는 기존 앱을 먼저 멈춥니다.

```sh
docker compose stop reportanchor
docker compose -p restored run --build --rm --no-deps -v "../reportanchor-backups:/backup:ro" reportanchor tar -xzf /backup/reportanchor.tar.gz -C /data
docker compose -p restored up -d
```

이후 복원한 앱을 관리할 때도 `-p restored`를 사용합니다. Ollama 모델 볼륨은 이 백업에 포함되지 않습니다.

> Docker 설정과 테스트는 오프라인에서 검증했습니다. 실제 이미지 빌드와 컨테이너 실행은 아직 확인하지 않았습니다.
