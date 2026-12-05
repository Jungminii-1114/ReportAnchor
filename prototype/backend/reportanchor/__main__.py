"""실행: `.venv\\Scripts\\python -m reportanchor` (backend 폴더에서)."""

import logging

JOB_POLL_PREFIX = "/api/jobs/"


class JobPollAccessFilter(logging.Filter):
    """`GET /api/jobs/...` 200 정상 폴링 접근 로그만 숨긴다(4xx·5xx와 다른 API 로그는 그대로 출력)."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        # uvicorn.access 형식: (client_addr, method, full_path, http_version, status_code)
        if isinstance(args, tuple) and len(args) == 5:
            _client, method, path, _version, status = args
            if method == "GET" and str(path).startswith(JOB_POLL_PREFIX) and str(status) == "200":
                return False
        return True


def main() -> None:
    import uvicorn

    from .app import create_app
    from .config import Settings

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    app = create_app(settings)
    # 127.0.0.1에만 바인딩한다(같은 네트워크의 다른 기기에서 접근 불가).
    # Config 생성 시 uvicorn이 로깅을 다시 구성하므로 필터는 그 뒤에 붙인다.
    config = uvicorn.Config(app, host="127.0.0.1", port=settings.port, log_level="info")
    logging.getLogger("uvicorn.access").addFilter(JobPollAccessFilter())
    uvicorn.Server(config).run()


if __name__ == "__main__":
    main()
