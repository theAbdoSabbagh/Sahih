"""Local Arabic proofreading UI and JSON API."""
from functools import lru_cache
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .decode import render
from .infer import load

app = FastAPI(title="Sahih", version="2.0")
get_model = lru_cache(maxsize=1)(load)


class Request(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    mode: Literal["balanced", "careful"] = "balanced"


@app.post("/correct")
def suggest(request: Request):
    model = get_model()
    edits = model.candidates([request.text])[0]
    margin = model.cfg[request.mode]
    changes = [{"before": request.text[e.start:e.end], "after": e.word,
                "start": e.start, "end": e.end} for e in edits if e.gain > margin]
    return {"correction": render(request.text, edits, margin), "changes": changes}


@app.get("/", response_class=HTMLResponse)
def home():
    return Path(__file__).with_name("demo.html").read_text("utf8")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765)
