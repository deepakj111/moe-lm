"""FastAPI inference server with SSE token streaming."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, nullcontext
import asyncio
import json
import os
from pathlib import Path
import queue
import threading
from typing import Any

import anyio
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import torch

from moe_lm.tokenizer import BPETokenizer
from moe_lm.utils import get_project_root, load_checkpoint, setup_logging

logger = setup_logging(__name__)


class ServerSettings(BaseSettings):
    host: str = "0.0.0.0"
    port: int = 8000
    model_dir: str = str(get_project_root() / "out")
    cors_origins: list[str] = ["*"]
    max_concurrent_requests: int = 2

    model_config = SettingsConfigDict(env_file=".env")


settings = ServerSettings()


class InferenceEngine:
    def __init__(self, model_dir: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")

        try:
            self.model, meta = load_checkpoint(self.device, Path(model_dir))
            self.model.eval()
        except FileNotFoundError as e:
            raise RuntimeError(str(e)) from e

        encoding_name = meta.get("encoding_name", "gpt2")
        self.tokenizer = BPETokenizer(encoding_name)
        logger.info(f"Loaded model and tokenizer ({encoding_name}).")

    def _autocast_ctx(self) -> Any:
        if not self.device.startswith("cuda"):
            return nullcontext()
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype)

    def _prepare_inputs(
        self, prompt: str, seed: int
    ) -> tuple[torch.Tensor, torch.Generator]:
        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)
        start_prompt = prompt if prompt else "\n"
        start_ids = self.tokenizer.encode(start_prompt)
        x = torch.tensor(start_ids, dtype=torch.long, device=self.device)[None, ...]
        return x, generator

    def generate(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        seed: int,
    ) -> str:
        x, generator = self._prepare_inputs(prompt, seed)
        prompt_len = min(x.size(1), self.model.config.block_size)

        with torch.no_grad():
            with self._autocast_ctx():
                y = self.model.generate(
                    x,
                    max_new_tokens,
                    temperature=temperature,
                    top_k=top_k if top_k > 0 else None,
                    generator=generator,
                )

        return self.tokenizer.decode(y[0, prompt_len:].tolist())

    def generate_stream_worker(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        seed: int,
        q: queue.Queue[tuple[str, str] | None],
        cancel_event: threading.Event | None = None,
    ) -> None:
        try:
            x, generator = self._prepare_inputs(prompt, seed)
            with torch.no_grad():
                with self._autocast_ctx():
                    for token_tensor in self.model.stream_generate(
                        x,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_k=top_k if top_k > 0 else None,
                        generator=generator,
                    ):
                        if cancel_event is not None and cancel_event.is_set():
                            break
                        q.put(
                            ("token", self.tokenizer.decode(token_tensor[0].tolist()))
                        )
        except Exception as e:
            logger.error(f"Error during stream generation: {e}")
            q.put(("error", str(e)))
        finally:
            q.put(None)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    engine = InferenceEngine(settings.model_dir)
    app.state.engine = engine
    app.state.generate_semaphore = asyncio.Semaphore(settings.max_concurrent_requests)
    yield
    logger.info("Shutting down server.")
    del engine
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(title="MoE-LM Inference API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=(settings.cors_origins != ["*"]),
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = str(get_project_root() / "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")


class GenerateRequest(BaseModel):
    prompt: str = "Title: "
    max_new_tokens: int = Field(default=256, ge=1, le=1024)
    temperature: float = Field(default=0.8, ge=0.0, le=5.0)
    top_k: int = Field(default=50, ge=0)
    stream: bool = False
    seed: int = 1337


class GenerateResponse(BaseModel):
    text: str


def get_engine(request: Request) -> InferenceEngine:
    if not hasattr(request.app.state, "engine"):
        raise HTTPException(status_code=503, detail="Inference engine not loaded")
    return request.app.state.engine


def get_semaphore(request: Request) -> asyncio.Semaphore:
    if not hasattr(request.app.state, "generate_semaphore"):
        raise HTTPException(status_code=503, detail="Concurrency semaphore not ready")
    return request.app.state.generate_semaphore


async def generate_stream(
    request: GenerateRequest, engine: InferenceEngine
) -> AsyncGenerator[str, None]:
    q: queue.Queue[tuple[str, str] | None] = queue.Queue()
    cancel_event = threading.Event()
    thread = threading.Thread(
        target=engine.generate_stream_worker,
        args=(
            request.prompt,
            request.max_new_tokens,
            request.temperature,
            request.top_k,
            request.seed,
            q,
            cancel_event,
        ),
        daemon=True,
    )
    thread.start()

    try:
        while True:
            item = await asyncio.to_thread(q.get)
            if item is None:
                break
            kind, payload = item
            if kind == "error":
                yield f"data: {json.dumps({'error': payload})}\n\n"
                break
            yield f"data: {json.dumps({'text': payload})}\n\n"

        yield "data: [DONE]\n\n"
    finally:
        cancel_event.set()


@app.get("/")
async def root() -> FileResponse:
    return FileResponse(os.path.join(static_dir, "index.html"))


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


async def stream_with_semaphore(
    generator: AsyncGenerator[str, None], sem: asyncio.Semaphore
) -> AsyncGenerator[str, None]:
    try:
        async for chunk in generator:
            yield chunk
    finally:
        sem.release()


@app.post("/generate", response_model=GenerateResponse)
async def generate_text(
    request: GenerateRequest,
    engine: InferenceEngine = Depends(get_engine),
    semaphore: asyncio.Semaphore = Depends(get_semaphore),
) -> Any:
    await semaphore.acquire()

    if request.stream:
        return StreamingResponse(
            stream_with_semaphore(generate_stream(request, engine), semaphore),
            media_type="text/event-stream",
        )

    try:
        output_text = await anyio.to_thread.run_sync(
            engine.generate,
            request.prompt,
            request.max_new_tokens,
            request.temperature,
            request.top_k,
            request.seed,
        )
        return GenerateResponse(text=output_text)
    finally:
        semaphore.release()


def main() -> None:
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
