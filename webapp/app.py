"""NumPy CLIP 图文检索演示。

运行：
    python webapp/app.py
然后打开 http://127.0.0.1:8000
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDENT = ROOT / "project4-multimodal-student"
sys.path.insert(0, str(STUDENT))

from clip import CLIP  # noqa: E402


class Engine:
    def __init__(self):
        self.model = CLIP()
        data = json.loads((STUDENT / "demo_data" / "cases.json").read_text(encoding="utf-8"))
        self.gallery = data["gallery"]
        base = STUDENT / "demo_data"
        image_vectors = [self.model.encode_image(base / row["image"]) for row in self.gallery]
        self.image_vectors = np.concatenate(image_vectors).astype("float32")
        self.text_vectors = self.model.encode_text([row["text"] for row in self.gallery]).astype("float32")

    def item(self, index, score):
        row = self.gallery[index]
        return {
            "rank": int(index) + 1,
            "article_id": row["article_id"],
            "image": "/demo_data/" + row["image"],
            "headline": row["headline"],
            "caption": row["caption"],
            "url": row["url"],
            "score": round(float(score), 6),
        }

    def ranked(self, scores, top_k):
        order = np.argsort(-np.asarray(scores), kind="stable")[:top_k]
        return [self.item(int(i), scores[int(i)]) for i in order]

    def text_to_image(self, query, top_k):
        vector = self.model.encode_text(query)[0]
        scores = self.image_vectors @ vector
        return self.ranked(scores, top_k)

    def image_to_text(self, path, top_k):
        vector = self.model.encode_image(path)[0]
        scores = self.text_vectors @ vector
        return self.ranked(scores, top_k)


engine = Engine()
app = FastAPI(title="NumPy CLIP 图文检索", version="1.0")
app.mount("/demo_data", StaticFiles(directory=str(STUDENT / "demo_data")), name="demo_data")
app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(HERE / "index.html")


@app.get("/api/gallery")
def gallery():
    return {
        "count": len(engine.gallery),
        "items": [engine.item(i, 0.0) for i in range(len(engine.gallery))],
    }


@app.get("/api/search/text")
def search_text(q: str = Query(..., min_length=1), top_k: int = Query(5, ge=1, le=10)):
    query = q.strip()
    if not query:
        raise HTTPException(status_code=400, detail="请输入一段文字")
    start = time.perf_counter()
    results = engine.text_to_image(query, top_k)
    return {
        "mode": "text",
        "query": query,
        "elapsed_ms": round((time.perf_counter() - start) * 1000),
        "results": results,
    }


@app.post("/api/search/image")
async def search_image(file: UploadFile = File(...), top_k: int = Form(5)):
    if top_k < 1 or top_k > 10:
        top_k = 5
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="图片是空的，请重新选择")
    if len(data) > 15 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="图片太大，请选择 15 MB 以内的文件")
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".upload") as handle:
            temp_path = handle.name
            handle.write(data)
        start = time.perf_counter()
        results = engine.image_to_text(temp_path, top_k)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="无法读取这张图片，请换一张试试") from exc
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)
    return {
        "mode": "image",
        "query": file.filename or "上传的图片",
        "elapsed_ms": round((time.perf_counter() - start) * 1000),
        "results": results,
    }


@app.get("/api/health")
def health():
    return {"ok": True, "gallery_size": len(engine.gallery)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8000")), log_level="info")
