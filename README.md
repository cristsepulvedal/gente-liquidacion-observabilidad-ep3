# Agente de Liquidación de Siniestros — Observabilidad (EP3, ISY1010)

Agente ReAct (LangChain + Ollama `hermes3`, embeddings `nomic-embed-text`, Chroma) que dictamina siniestros
según `poliza.txt`. Incluye métricas, trazabilidad, dashboard y controles de privacidad y seguridad.

## Archivos
| Archivo | Función |
|---|---|
| `asistente_final.py` | Agente y chat Streamlit; registra una línea por consulta en `metricas_agente.jsonl`; lote de evaluación en la barra lateral |
| `metricas.py` | Carga del log y cálculo de métricas |
| `dashboard.py` | Dashboard interactivo (filtros, KPIs, alertas por umbral) |
| `casos.json`, `poliza.txt` | Expedientes y normativa |
| `registro_resoluciones.json` | Memoria de largo plazo (dictámenes) |
| `test_metricas.py` | Pruebas: guardrail, enmascarado de PII y métricas |

## Ejecución
1. Instalar [Ollama](https://ollama.com) y ejecutar `ollama pull hermes3` y `ollama pull nomic-embed-text`.
2. `pip install -r requirements.txt`
3. Agente: `streamlit run asistente_final.py` (puerto 8501).
4. Barra lateral → **Evaluación de observabilidad** → elegir variantes y repeticiones → **Ejecutar evaluación**
   (usa un registro temporal; no altera la memoria real).
5. Dashboard: `streamlit run dashboard.py --server.port 8502`. En Windows, `iniciar.bat` levanta ambos.
6. Pruebas: `python test_metricas.py`

## Métricas
| Métrica | Definición |
|---|---|
| Precisión del agente | El agente registró el dictamen y coincide con la regla de la póliza (un rescate cuenta como fallo) |
| Precisión del sistema | Igual, pero incluyendo lo resuelto por el rescate en código |
| Consistencia | Repeticiones del mismo caso y variante con el mismo resultado (requiere ≥2 repeticiones) |
| Frecuencia de errores | Rescates, bucles de herramienta (≥3 repeticiones), formato ReAct inválido (`_Exception`), plan incompleto |
| Latencia | Total y del ciclo ReAct, p50/p95, por ruta |
| Recursos | RAM del proceso, CPU del sistema |

Variabilidad: cada expediente se prueba con 4 formas de entrada (`id_simple`, `id_informal`, `relato`, `con_pii`).

## Seguridad y privacidad
- RUT, correo y teléfono se enmascaran antes de llegar al LLM, a la memoria y a los logs.
- Guardrail contra inyección de prompt; los bloqueos quedan registrados.
- Casos fuera de póliza o sobre el tope se escalan a un revisor humano (Art. 8); cada dictamen queda auditado.
- El modelo corre en local (Ollama): los datos no salen del equipo.
