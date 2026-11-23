"""Dashboard de observabilidad. Ejecutar: streamlit run dashboard.py --server.port 8502"""
import pandas as pd
import streamlit as st

import metricas

st.set_page_config(page_title="Observabilidad - Agente de Liquidación", page_icon="📊", layout="wide")
st.title("📊 Observabilidad del Agente de Liquidación")

todo = metricas.cargar()
if todo.empty:
    st.warning("No hay datos en metricas_agente.jsonl. Usa el chat o ejecuta la evaluación del agente.")
    st.stop()

with st.sidebar:
    st.header("Filtros")
    esc = st.multiselect("Escenario", sorted(todo["escenario"].unique()), default=sorted(todo["escenario"].unique()))
    cas = st.multiselect("Expediente", sorted(todo["id_caso"].dropna().unique()), default=sorted(todo["id_caso"].dropna().unique()))
    var = st.multiselect("Variante", sorted(todo["variante"].unique()), default=sorted(todo["variante"].unique()))
    u_prec = st.slider("Umbral precisión del agente (%)", 0, 100, 80)
    u_lat = st.number_input("Umbral latencia p95 (s)", value=60.0)
df = todo[todo["escenario"].isin(esc) & todo["variante"].isin(var) & (todo["id_caso"].isin(cas) | todo["id_caso"].isna())]
r = df[df["react"]]
m = metricas.calcular(df)
if not m:
    st.info("No hay ejecuciones ReAct con estos filtros.")
    st.stop()

c = st.columns(6)
c[0].metric("Ejecuciones ReAct", m["n_react"])
c[1].metric("Precisión del agente", f"{m['precision_agente']:.0%}", help="Dictamen correcto registrado por el agente, sin rescate")
c[2].metric("Precisión del sistema", f"{m['precision_sistema']:.0%}", help="Incluye lo resuelto por el rescate (regla en código)")
c[3].metric("Tasa de rescate", f"{m['tasa_rescate']:.0%}", help="Ejecuciones donde el agente no registró el dictamen")
c[4].metric("Consistencia", "n/d" if m["consistencia"] is None else f"{m['consistencia']:.0%}",
            help="Repeticiones del mismo caso y variante con igual resultado. Requiere ≥2 repeticiones")
c[5].metric("Latencia p50 / p95", f"{m['lat_p50']:.0f}s / {m['lat_p95']:.0f}s")
if m["precision_agente"] * 100 < u_prec:
    st.error(f"Alerta: precisión del agente {m['precision_agente']:.0%} bajo el umbral de {u_prec}%.")
if m["lat_p95"] > u_lat:
    st.error(f"Alerta: latencia p95 {m['lat_p95']:.0f}s sobre el umbral de {u_lat:g}s.")

t1, t2, t3, t4 = st.tabs(["Precisión y consistencia", "Latencia", "Errores y trazabilidad", "Recursos y seguridad"])
with t1:
    a, b = st.columns(2)
    a.subheader("Precisión del agente por expediente")
    a.bar_chart(r.groupby("id_caso")["agente_ok"].mean())
    b.subheader("Precisión del agente por variante")
    b.bar_chart(r.groupby("variante")["agente_ok"].mean())
    st.subheader("Resultado por expediente (RESCATE = el agente no registró)")
    st.dataframe(pd.crosstab(r["id_caso"], r["resultado"]), use_container_width=True)

with t2:
    a, b = st.columns(2)
    a.subheader("Latencia por ejecución (s)")
    a.line_chart(df.reset_index(drop=True)["latencia_total_seg"])
    b.subheader("Latencia media por ruta (s)")
    b.bar_chart(df.groupby("ruta")["latencia_total_seg"].mean())
    a, b = st.columns(2)
    a.subheader("Pasos ReAct por expediente")
    a.bar_chart(r.groupby("id_caso")["pasos_react"].mean())
    b.metric("Pasos promedio (plan ideal: 5)", f"{m['pasos_prom']:.1f}")
    b.metric("Latencia ReAct vs total", f"{r['latencia_react_seg'].sum() / r['latencia_total_seg'].sum():.0%} en el ciclo ReAct")

with t3:
    a, b = st.columns(2)
    a.subheader("Frecuencia de problemas (ejecuciones)")
    a.bar_chart(pd.Series({"Rescate (no registró)": r["rescate_fallback"].sum(), "Bucle de herramienta (≥3 repeticiones)": r["bucle"].sum(),
                           "Formato ReAct inválido": (r["errores_formato"] > 0).sum(), "Plan incompleto": (~r["plan_completo"]).sum(),
                           "Excepción del agente": r["error"].notna().sum()}))
    b.subheader("Herramientas más usadas")
    b.bar_chart(pd.Series([t for ts in r["herramientas_usadas"] for t in ts]).value_counts())
    st.subheader("Ejecuciones con problemas (traza)")
    mal = r[r["rescate_fallback"] | r["bucle"] | (r["errores_formato"] > 0) | ~r["plan_completo"]].copy()
    mal["secuencia"] = mal["herramientas_usadas"].map(" → ".join)
    st.dataframe(mal[["timestamp", "id_caso", "variante", "latencia_total_seg", "pasos_react", "rescate_fallback", "secuencia"]],
                 use_container_width=True)

with t4:
    a, b = st.columns(2)
    a.subheader("RAM del proceso (MB)")
    a.line_chart(df.reset_index(drop=True)["ram_mb"])
    b.subheader("CPU del sistema (%)")
    b.line_chart(df.reset_index(drop=True)["cpu_pct"])
    st.caption("El LLM corre en Ollama: la RAM mide solo Streamlit/LangChain; la CPU es del sistema completo.")
    st.subheader("Eventos de seguridad (guardrail)")
    seg = todo[todo["bloqueado"]]
    st.dataframe(seg[["timestamp", "input_sanitizado", "error"]] if not seg.empty else pd.DataFrame({"estado": ["Sin bloqueos"]}),
                 use_container_width=True)
    st.caption("PII (RUT, correo, teléfono) se enmascara antes de llegar al LLM, a la memoria y a los logs.")
