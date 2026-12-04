"""Serve fraud predictions and per-transaction SHAP explanations."""

from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from .train import DECISION_THRESHOLD, FEATURE_COLUMNS, MODELS_DIR


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    monto_clp: int = Field(gt=0)
    hora_transaccion: int = Field(ge=0, le=23)
    es_internacional: int = Field(ge=0, le=1)
    intentos_fallidos_previos: int = Field(ge=0)
    antiguedad_cuenta_dias: int = Field(ge=0)
    ratio_monto_vs_promedio_cliente: float = Field(gt=0)


class Prediction(BaseModel):
    es_fraude: bool
    probabilidad_fraude: float
    explicacion_auditoria: dict[str, float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = joblib.load(MODELS_DIR / "fraud_model.joblib")
    explainer = joblib.load(MODELS_DIR / "shap_explainer.joblib")
    if list(model.feature_names_in_) != FEATURE_COLUMNS:
        raise RuntimeError("El modelo guardado no coincide con las variables de la API.")
    app.state.model = model
    app.state.explainer = explainer
    yield


app = FastAPI(title="Fraude ML API", lifespan=lifespan)


@app.get("/", summary="Verificar disponibilidad")
def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction, summary="Evaluar una transacción")
def predict(transaction: Transaction, request: Request) -> Prediction:
    features = pd.DataFrame([transaction.model_dump()], columns=FEATURE_COLUMNS)
    model = request.app.state.model
    explainer = request.app.state.explainer
    fraud_score = float(model.predict_proba(features)[0, 1])
    shap_values = explainer.shap_values(features)[0]

    return Prediction(
        es_fraude=fraud_score >= DECISION_THRESHOLD,
        probabilidad_fraude=fraud_score,
        explicacion_auditoria={
            name: float(value)
            for name, value in zip(FEATURE_COLUMNS, shap_values, strict=True)
        },
    )
