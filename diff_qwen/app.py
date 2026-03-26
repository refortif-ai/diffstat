"""FastAPI application for side-by-side safetensor model comparison."""
from __future__ import annotations

import asyncio
import gc
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .model_loader import ModelHandle
from .stats import compute_compare_stats, compute_quick_compare, compute_tensor_stats

STATIC_DIR = Path(__file__).parent / "static"

# Single-thread executor to serialize tensor computations (memory safety)
_executor = ThreadPoolExecutor(max_workers=1)
_compute_lock = asyncio.Lock()


def create_app(model_a_path: str, model_b_path: str) -> FastAPI:
    app = FastAPI(title="diff-qwen", version="0.1.0")

    model_a = ModelHandle(model_a_path)
    model_b = ModelHandle(model_b_path)

    # Build aligned layer list
    all_names = []
    seen = set()
    for name in model_a.tensor_names():
        all_names.append(name)
        seen.add(name)
    for name in model_b.tensor_names():
        if name not in seen:
            all_names.append(name)

    # Store on app state
    app.state.model_a = model_a
    app.state.model_b = model_b
    app.state.all_names = all_names

    @app.get("/api/models")
    async def get_models():
        layers = []
        for name in all_names:
            entry = {"name": name, "in_a": model_a.has_tensor(name), "in_b": model_b.has_tensor(name)}
            if model_a.has_tensor(name):
                meta = model_a.get_meta(name)
                entry["shape_a"] = list(meta.shape)
                entry["dtype_a"] = meta.dtype
            if model_b.has_tensor(name):
                meta = model_b.get_meta(name)
                entry["shape_b"] = list(meta.shape)
                entry["dtype_b"] = meta.dtype
            layers.append(entry)
        return {
            "model_a": {"path": str(model_a.path), "name": model_a.name},
            "model_b": {"path": str(model_b.path), "name": model_b.name},
            "num_layers": len(layers),
            "layers": layers,
        }

    @app.get("/api/layer/{name:path}/stats")
    async def get_layer_stats(name: str, model: str = Query("a", pattern="^[ab]$")):
        handle = model_a if model == "a" else model_b
        if not handle.has_tensor(name):
            raise HTTPException(404, f"Tensor '{name}' not found in model {model}")

        async with _compute_lock:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(_executor, _compute_stats, handle, name)
        return JSONResponse(result)

    @app.get("/api/layer/{name:path}/diff")
    async def get_layer_diff(name: str):
        if not model_a.has_tensor(name) or not model_b.has_tensor(name):
            raise HTTPException(404, f"Tensor '{name}' not found in both models")

        async with _compute_lock:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(_executor, _compute_diff, model_a, model_b, name)
        return JSONResponse(result)

    @app.get("/api/overview")
    async def get_overview():
        """SSE stream: yields one comparison result per shared layer."""
        async def event_stream():
            shared = [n for n in all_names if model_a.has_tensor(n) and model_b.has_tensor(n)]
            for i, name in enumerate(shared):
                async with _compute_lock:
                    loop = asyncio.get_event_loop()
                    result = await loop.run_in_executor(
                        _executor, _compute_overview_item, model_a, model_b, name
                    )
                event_data = json.dumps({"index": i, "total": len(shared), "name": name, **result})
                yield f"data: {event_data}\n\n"
            yield "data: {\"done\": true}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    # Serve static files (must be last to not shadow API routes)
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

    return app


def _compute_stats(handle: ModelHandle, name: str) -> dict:
    tensor = handle.load_tensor(name)
    result = compute_tensor_stats(tensor)
    result["name"] = name
    del tensor
    gc.collect()
    return result


def _compute_diff(model_a: ModelHandle, model_b: ModelHandle, name: str) -> dict:
    ta = model_a.load_tensor(name)
    tb = model_b.load_tensor(name)
    result = compute_compare_stats(ta, tb)
    result["name"] = name
    del ta, tb
    gc.collect()
    return result


def _compute_overview_item(model_a: ModelHandle, model_b: ModelHandle, name: str) -> dict:
    ta = model_a.load_tensor(name)
    tb = model_b.load_tensor(name)
    result = compute_quick_compare(ta, tb)
    del ta, tb
    gc.collect()
    return result
