"""Carga y cálculo de métricas desde metricas_agente.jsonl (lo usa dashboard.py)."""
import json
import os

import pandas as pd

ARCHIVO = "metricas_agente.jsonl"
PLAN = ["obtener_expediente_caso", "consultar_resoluciones_previas", "consultar_normativa_rag",
        "evaluar_cobertura", "registrar_resolucion_final"]


def _lista(x):
    # Compatibilidad: las primeras versiones del log guardaban un texto "a, b" o "Ninguna"
    if isinstance(x, list):
        return x
    return [] if x in (None, "Ninguna", "") else [t.strip() for t in str(x).split(",")]


def cargar(ruta=ARCHIVO) -> pd.DataFrame:
    if not os.path.exists(ruta):
        return pd.DataFrame()
    with open(ruta, encoding="utf-8") as f:
        df = pd.DataFrame([json.loads(l) for l in f if l.strip()])
    for col, defecto in (("escenario", "chat"), ("variante", "chat")):
        df[col] = df[col].fillna(defecto) if col in df else defecto
    df["herramientas_usadas"] = df["herramientas_usadas"].map(_lista)
    df["error"] = df["error"].where(~df["error"].isin(["Ninguno", ""]), None)
    df["bloqueado"] = df["ruta"] == "bloqueo_seguridad_guardrail"
    df["react"] = df["pasos_react"] > 0
    df["errores_formato"] = df["herramientas_usadas"].map(lambda t: t.count("_Exception"))
    df["bucle"] = df["herramientas_usadas"].map(lambda t: max((t.count(x) for x in set(t)), default=0) >= 3)
    df["plan_completo"] = df["herramientas_usadas"].map(lambda t: all(p in t for p in PLAN))
    # El agente acierta solo si NO lo rescató el código y el dictamen coincide con la regla
    df["agente_ok"] = df["react"] & (df["precision"] == 1) & ~df["rescate_fallback"]
    df["resultado"] = df["veredicto"].where(~df["rescate_fallback"], "RESCATE")
    return df


def calcular(df: pd.DataFrame) -> dict:
    r = df[df["react"]]
    if r.empty:
        return {}
    grupos = [g["resultado"].value_counts().iloc[0] / len(g) for _, g in r.groupby(["id_caso", "variante"]) if len(g) >= 2]
    return {
        "n_react": len(r),
        "precision_agente": r["agente_ok"].mean(),
        "precision_sistema": (r["precision"] == 1).mean(),  # incluye lo que resolvió el rescate
        "tasa_rescate": r["rescate_fallback"].mean(),
        "plan_completo": r["plan_completo"].mean(),
        "bucles": r["bucle"].mean(),
        "errores_formato_prom": r["errores_formato"].mean(),
        "consistencia": sum(grupos) / len(grupos) if grupos else None,
        "lat_p50": r["latencia_total_seg"].quantile(0.5),
        "lat_p95": r["latencia_total_seg"].quantile(0.95),
        "pasos_prom": r["pasos_react"].mean(),
    }
