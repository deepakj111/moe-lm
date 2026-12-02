"""Tests for the FastAPI inference server."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
import safetensors.torch
import torch

from moe_lm.model import GPT, GPTConfig
from moe_lm.tokenizer import BPETokenizer
from scripts import serve


def _create_dummy_checkpoint(model_dir: Path) -> None:
    tokenizer = BPETokenizer("gpt2")
    config = GPTConfig(
        vocab_size=tokenizer.padded_vocab_size(),
        block_size=32,
        n_layer=1,
        n_head=2,
        n_kv_head=1,
        n_embd=32,
        n_experts=2,
        num_experts_per_tok=1,
    )
    model = GPT(config)
    safetensors.torch.save_model(model, str(model_dir / "model.safetensors"))
    torch.save(
        {"config": config, "iter_num": 0, "encoding_name": "gpt2"},
        model_dir / "ckpt_meta.pt",
    )


def test_serve_endpoints(tmp_path: Path, monkeypatch):
    _create_dummy_checkpoint(tmp_path)
    monkeypatch.setattr(serve.settings, "model_dir", str(tmp_path))

    with TestClient(serve.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        resp = client.post(
            "/generate",
            json={
                "prompt": "Title: Test",
                "max_new_tokens": 4,
                "temperature": 0.0,
                "top_k": 0,
                "stream": False,
                "seed": 42,
            },
        )
        assert resp.status_code == 200
        assert isinstance(resp.json()["text"], str)

        with client.stream(
            "POST",
            "/generate",
            json={
                "prompt": "Title: Test",
                "max_new_tokens": 3,
                "temperature": 0.8,
                "top_k": 10,
                "stream": True,
                "seed": 42,
            },
        ) as stream_resp:
            assert stream_resp.status_code == 200
            lines = [line for line in stream_resp.iter_lines() if line]
            assert lines[-1] == "data: [DONE]"
            tokens = [
                json.loads(line.removeprefix("data: "))["text"] for line in lines[:-1]
            ]
            assert len(tokens) == 3

        invalid = client.post(
            "/generate",
            json={"prompt": "Title: Test", "max_new_tokens": 0},
        )
        assert invalid.status_code == 422
