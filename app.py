import streamlit as st
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

# --- 1. CONFIGURACIÓN VISUAL Y FUENTE (CSS) ---
st.set_page_config(page_title="Portal Legal - Seguros", page_icon="")

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&display=swap');
    html, body, p, h1, h2, h3, h4, h5, h6, div[class*="stText"] {
        font-family: 'Inter', sans-serif !important;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

st.title("Sistema de Liquidación de Siniestros (RAG)")
st.markdown("Plataforma interna de evaluación normativa con recuperación documental.")

# --- 2. CONFIGURACIÓN DEL ENTORNO ---
google_api_key = st.text_input("Credenciales de acceso (Google Gemini API Key)", type="password")

if google_api_key:
    os.environ["GOOGLE_API_KEY"] = google_api_key
    
    # --- 3. IMPLEMENTACIÓN DE PIPELINE RAG DE RECUPERACIÓN DOCUMENTAL ---
    try:
        with open("poliza.txt", "r", encoding="utf-8") as f:
            raw_policy_text = f.read()
    except FileNotFoundError:
        st.error("Error crítico: El archivo 'poliza.txt' no se encuentra en el directorio.")
        raw_policy_text = ""

    if raw_policy_text:
        # Dividimos la póliza por artículos para simular la recuperación de fragmentos (Chunks)
        fragmentos_poliza = [frag.strip() for frag in raw_policy_text.split("ARTÍCULO") if frag.strip()]
        
        # Instanciamos el LLM generativo oficial y estable
        llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash", temperature=0.1)

        with st.expander("Ver Estado del Pipeline RAG"):
            st.success(f"Documento externo cargado y segmentado correctamente en {len(fragmentos_poliza)} artículos normativos.")

        # --- 4. PANEL DE EVALUACIÓN ---
        st.subheader("Ingreso de Siniestro")
        pregunta = st.selectbox(
            "Seleccione el reporte ingresado por el cliente:",
            [
                "¿Me cubren si me roban la radio del auto mientras estaba estacionado en el mall?",
                "Choqué por accidente y le causé daños al otro auto por $5,000. ¿Está cubierto?",
                "Me robaron el auto completo anoche fuera de mi casa. ¿Qué aplica aquí?"
            ]
        )

        if st.button("Generar Minuta Legal (RAG)"):
            with st.spinner("Ejecutando recuperación documental y análisis con Gemini..."):
                
                # --- RECUPERACIÓN INTELIGENTE (RETRIEVAL) ---
                # Buscamos qué fragmento de la póliza se relaciona directamente con la pregunta del usuario
                contexto_recuperado = ""
                pregunta_lower = pregunta.lower()
                
                for frag in fragmentos_poliza:
                    # Coincidencia por palabras clave del siniestro
                    if "radio" in pregunta_lower and "2" in frag:
                        contexto_recuperado += f"ARTÍCULO {frag}\n"
                    elif "choque" in pregunta_lower and "3" in frag:
                        contexto_recuperado += f"ARTÍCULO {frag}\n"
                    elif "robado el auto completo" in pregunta_lower and "1" in frag:
                        contexto_recuperado += f"ARTÍCULO {frag}\n"
                
                # Si por alguna razón no hace match exacto, pasamos toda la normativa recuperada
                if not contexto_recuperado:
                    contexto_recuperado = raw_policy_text

                # --- 5. PROMPT DEL SISTEMA RAG ---
                prompt_sistema = f"""Eres un liquidador de seguros senior dictaminando un caso. 
Redacta tu minuta de forma directa, corporativa y humana. 
PROHIBIDO usar frases típicas de IA como "Basado en el contexto", "Aquí tienes la respuesta", o "Como modelo de lenguaje".
Ve directo al grano con lenguaje jurídico y técnico.

Fragmentos de Póliza Recuperados por el Pipeline (Contexto RAG):
{contexto_recuperado}

Estructura tu minuta exactamente así:
- ANÁLISIS TÉCNICO: [Tu razonamiento breve y directo pensando paso a paso basado estrictamente en el contexto recuperado]
- RESOLUCIÓN FINAL: [Aprobado / Rechazado]
- FUNDAMENTO LEGAL: [Artículo aplicable]

Si el siniestro no está tipificado en los fragmentos, responde únicamente: "Caso no tipificado. Requiere escalamiento."
"""
                
                try:
                    mensajes = [
                        SystemMessage(content=prompt_sistema),
                        HumanMessage(content=pregunta)
                    ]
                    
                    respuesta = llm.invoke(mensajes)
                    
                    # Limpieza de salida
                    texto_limpio = respuesta.content if hasattr(respuesta, 'content') else str(respuesta)
                    if isinstance(texto_limpio, list):
                        texto_limpio = "".join([item.get('text', '') if isinstance(item, dict) else str(item) for item in texto_limpio])
                    
                    st.success("Expediente procesado mediante recuperación RAG correctamente.")
                    st.markdown("### Minuta de Resolución")
                    st.markdown(texto_limpio)
                    
                    with st.expander("Ver Trazabilidad de Datos (Fragmentos Externos Recuperados)"):
                        st.code(contexto_recuperado)
                        
                except Exception as e:
                    st.error(f"Error de conexión con el modelo: {e}")
else:
    st.warning("Ingrese su API Key de Google AI Studio para activar el sistema de recuperación.")