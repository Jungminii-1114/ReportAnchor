"""Serve a downloaded Zoro-1 checkpoint on this machine with the System One request/response shape.

The official server (trida-stack `serve_decide.py`) needs SGLang and a CUDA GPU. On Apple Silicon this wrapper
uses the checkpoint's own `zoro_decide.Decider`, whose request validation and encoding are trida-stack's
`decide_request.py` unchanged. Only direct decisions are served (`reasoning: false`).

Differences from the official server that matter for evaluation:
- `usage.input_tokens` is the **untruncated** state length (image tokens + 2 included), so a caller can see when
  the state exceeded MAX_STATE and was cut. The official server reports tokens after the cut.
- `state_truncated` and `image_tokens` are extra fields.
- It binds to 127.0.0.1 only and serves one request at a time.

    python scripts/zoro_local_server.py /path/to/Zoro-1/snapshot --port 30001
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="Local Zoro-1 snapshot directory (with zoro_decide.py)")
    parser.add_argument("--port", type=int, default=30001)
    parser.add_argument("--model-id", default="trillionlabs/Zoro-1",
                        help="Value returned as `model`; set REPORTANCHOR_ZORO_MODEL to the same value")
    parser.add_argument("--device", default=None, help="mps, cuda or cpu (default: the decider's choice)")
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    if not (checkpoint / "zoro_decide.py").is_file() or not (checkpoint / "decision_head.pt").is_file():
        parser.error(f"{checkpoint} is not a Zoro-1 snapshot with zoro_decide.py and decision_head.pt")
    sys.path.insert(0, str(checkpoint))
    from decide_request import MAX_STATE, VISION, RequestError, image_input, parse  # noqa: E402
    from decide_request import _user  # noqa: E402 - same tokenization the encoder uses
    from zoro_decide import Decider  # noqa: E402

    import uvicorn
    from fastapi import Body, FastAPI
    from fastapi.responses import JSONResponse

    started = time.perf_counter()
    decider = Decider(str(checkpoint), device=args.device)
    print(f"MODEL_READY device={decider.device} load_s={time.perf_counter() - started:.1f}", flush=True)
    lock = threading.Lock()
    app = FastAPI()

    def invalid(message: str) -> JSONResponse:
        return JSONResponse({"detail": [{"loc": ["body"], "msg": message, "type": "value_error"}]}, status_code=422)

    @app.get("/health")
    def health() -> dict:
        return {"model": args.model_id, "revision": checkpoint.name, "device": decider.device}

    @app.get("/v1/models")
    def models() -> dict:
        return {"object": "list", "data": [{"id": args.model_id, "object": "model", "revision": checkpoint.name}]}

    @app.post("/v1/systemone")
    def systemone(body: dict = Body(...)):
        for key in ("state", "model", "questions"):
            if key not in body:
                return invalid(f"the body has no {key!r}")
        if not isinstance(body["model"], str) or not body["model"].strip():
            return invalid('"model" must be a non-empty string')
        if body.get("reasoning", False) is not False:
            return invalid("this local server serves direct decisions only; send reasoning: false")
        images = body.get("images") or []
        if not isinstance(images, list) or len(images) > 1:
            return invalid("this model takes at most one image per request")
        image = images[0] if images else None
        if isinstance(image, dict):
            image = image.get("url")
        request = {k: body[k] for k in ("state", "questions", "min_image_pixels", "max_image_pixels") if k in body}
        try:
            parsed = parse(request, image)
            image_tokens = 0
            if parsed.image is not None:
                image_tokens = image_input(parsed.image, decider.proc, parsed.max_image_pixels,
                                           parsed.min_image_pixels)[2]
            state_tokens = 1 + (image_tokens + len(VISION) - 1 if image_tokens else 0) + len(
                _user(decider.tok, parsed.state))
            with lock:
                result = decider.decide(request, image=image, reasoning=False)
        except RequestError as exc:
            return invalid(str(exc))
        print(f"MODEL_DECISION image={bool(image)} image_tokens={image_tokens} state_tokens={state_tokens} "
              f"ms={result['timing_ms']}", flush=True)
        return {"model": args.model_id, "answers": result["answers"],
                "usage": {"input_tokens": state_tokens, "output_tokens": 0},
                "timing_ms": result["timing_ms"], "image_tokens": image_tokens,
                "state_truncated": state_tokens > MAX_STATE}

    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
