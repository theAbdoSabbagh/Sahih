"""Local FastAPI demo. Run with python -m sahih.demo."""
from functools import lru_cache

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .infer import correct, load

app = FastAPI(title="Sahih")
get_model = lru_cache(maxsize=1)(load)


class Request(BaseModel):
    text: str = Field(min_length=1, max_length=500)


@app.post("/correct")
def suggest(request: Request):
    return {"correction": correct(get_model(), request.text)}


@app.get("/", response_class=HTMLResponse)
def home():
    return """<!doctype html>
<html lang="ar" dir="rtl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>صحيح | Sahih</title>
<style>
body{background:#f4f6ef;color:#153d35;font:20px/1.8 system-ui;margin:10vh auto;
max-width:36rem;padding:1rem}h1{margin:0}small{color:#51675e}
textarea,output{box-sizing:border-box;display:block;width:100%;padding:1rem;
font:inherit;border-radius:12px;border:1px solid #9ebbaf;background:white;white-space:pre-wrap}
button{background:#145649;color:white;border:none;border-radius:12px;padding:.4rem 2rem;
font:inherit;margin:1rem 0;cursor:pointer}output{overflow-wrap:anywhere}
</style>
<h1>صحيح <small>Sahih</small></h1>
<p>اقتراحات لتصحيح بعض حروف الجر والكلمات الشائعة. راجع النتيجة قبل اعتمادها.</p>
<form><label for="sentence">النص</label>
<textarea required maxlength="500" rows="3" id="sentence">ذهبت في المدرسة صباحا.</textarea>
<button>اقترح تصحيحًا</button></form>
<label for="result">الاقتراح</label><output id="result" aria-live="polite"></output>
<script>
document.querySelector('form').onsubmit=async e=>{
 e.preventDefault();
 const out=document.querySelector('output');
 out.textContent='جارٍ التحليل…';
 try {
  const r=await fetch('/correct',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({text:document.querySelector('textarea').value})});
  if(!r.ok) throw Error();
  out.textContent=(await r.json()).correction;
 } catch {out.textContent='تعذر تحليل النص.'}
};
</script></html>"""


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
