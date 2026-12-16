"""LLM-Prop Crystal Property Prediction API.

GET  /          interactive crystal property prediction demo (with NaCl & AcOBr presets from Table 1)
GET  /health    liveness + model metadata (property, task_type, mlflow_run_id)
POST /predict   {"description": "...", "material_id": "..."} -> predicted property + latency
Every prediction is appended to logs/predictions.jsonl for Evidently drift monitoring.
"""
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.predictor import Predictor

MODEL_DIR = os.getenv("MODEL_DIR", "models")
LOG_PATH = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))
logging.basicConfig(level=logging.INFO, format='{"level":"%(levelname)s","msg":%(message)s}')
log = logging.getLogger("llmprop")

app = FastAPI(
    title="LLM-Prop API",
    version="1.0.0",
    description="Predicts crystal properties from Robocrystallographer descriptions (Rubungo et al., 2025).",
)
predictor = Predictor(MODEL_DIR)


class CrystalInput(BaseModel):
    material_id: str = Field("", max_length=120, examples=["mp-22862"])
    description: str = Field(
        ...,
        min_length=3,
        max_length=20_000,
        examples=[
            "NaCl is Tetraauricupride structured and crystallizes in the cubic Pm-3m space group. "
            "Na1+ is bonded in a body-centered cubic geometry to eight equivalent Cl1- atoms. "
            "All Na-Cl bond lengths are 3.03 Å."
        ],
    )


class PredictionResponse(BaseModel):
    property_name: str
    task_type: str
    unit: str
    prediction: float | str
    probability: float | None = None
    raw_score: float
    preprocessed_preview: str
    latency_ms: float
    model_run_id: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_run_id": predictor.config["mlflow_run_id"],
        "property_name": predictor.property_name,
        "task_type": predictor.task_type,
        "backbone": predictor.config["backbone"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(crystal: CrystalInput):
    t0 = time.perf_counter()
    text = crystal.description.strip()
    out = predictor.predict(text)
    latency = round((time.perf_counter() - t0) * 1000, 2)
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "material_id": crystal.material_id,
        "text_length": len(text),
        "word_count": len(text.split()),
        "property_name": out["property_name"],
        "prediction": out["prediction"],
        "raw_score": out["raw_score"],
        "latency_ms": latency,
    }
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    log.info(json.dumps(record))
    return {**out, "latency_ms": latency, "model_run_id": predictor.config["mlflow_run_id"]}


@app.get("/", response_class=HTMLResponse)
def home():
    prop = predictor.property_name
    unit = predictor.unit
    nacl_desc = (
        "NaCl is Tetraauricupride structured and crystallizes in the cubic Pm-3m space group. "
        "Na1+ is bonded in a body-centered cubic geometry to eight equivalent Cl1- atoms. "
        "All Na-Cl bond lengths are 3.03 Å. "
        "Cl1- is bonded in a body-centered cubic geometry to eight equivalent Na1+ atoms."
    )
    acobr_desc = (
        "AcOBr is Matlockite structured and crystallizes in the tetragonal P4/nmm space group. "
        "Ac3+ is bonded in a 4-coordinate geometry to four equivalent O2- and five equivalent Br1- atoms. "
        "All Ac-O bond lengths are 2.49 Å. "
        "There are four shorter (3.40 Å) and one longer (3.54 Å) Ac-Br bond length."
    )
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>LLM-Prop Predictor</title>
<style>body{{font-family:system-ui;max-width:720px;margin:40px auto;padding:0 16px}}
input,textarea{{width:100%;padding:8px;margin:6px 0 14px;box-sizing:border-box}}
button{{padding:10px 16px;margin-right:8px;cursor:pointer}}
pre{{background:#f4f4f4;padding:12px;white-space:pre-wrap}}</style></head>
<body><h1>LLM-Prop Crystal Property Predictor</h1>
<p>Active target: <b>{prop}</b> ({unit}) · Backbone: <code>{predictor.config["backbone"]}</code></p>
<label>Material ID (optional)<input id="m" value="mp-NaCl-demo"></label>
<label>Crystal Description (Robocrystallographer text)
<textarea id="d" rows="6">{nacl_desc}</textarea></label>
<button onclick="go()">Predict {prop}</button>
<button onclick="loadAcOBr()">Load AcOBr example (Table 1)</button>
<pre id="out"></pre>
<script>
function loadAcOBr(){{
  document.getElementById('m').value='mp-AcOBr-demo';
  document.getElementById('d').value={json.dumps(acobr_desc)};
}}
async function go(){{
  const r=await fetch('predict',{{method:'POST',headers:{{'Content-Type':'application/json'}},
    body:JSON.stringify({{
      material_id:document.getElementById('m').value,
      description:document.getElementById('d').value
    }})}});
  document.getElementById('out').textContent=JSON.stringify(await r.json(),null,2);
}}
</script>
<p><a href="docs">API docs</a> · <a href="health">health</a></p></body></html>"""
