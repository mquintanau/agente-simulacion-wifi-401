"""
agent.py — Grafo LangGraph que orquesta la simulación WiFi 401.

Flujo:
    usuario → analista → modelador → [tools] → interprete → validador → END
                              ↑__________________________________|
                              (reintento si validacion_ok=False, máx 2 veces)

LLM: Gemini (Google AI Studio) vía ChatGoogleGenerativeAI.
  • API key : variable de entorno GOOGLE_API_KEY
  • Modelo  : variable de entorno GEMINI_MODEL (por defecto gemini-2.5-flash)
"""
import os
import ast
import json
import logging
from typing import Annotated, Optional, TypedDict

from langchain_core.messages import (
    SystemMessage, HumanMessage, AIMessage, ToolMessage
)
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from sim_loader import sim
from tools import TOOLS
from prompts import (
    ANALISTA_PROMPT,
    MODELADOR_PROMPT,
    INTERPRETE_PROMPT,
    VALIDADOR_PROMPT,
)

logger = logging.getLogger(__name__)

MAX_REINTENTOS = 2
INTENCIONES_VALIDAS = ["path_loss", "des", "sensibilidad", "validacion", "explicacion", "what_if"]


# =====================================================================
# Estado del grafo
# =====================================================================
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    intencion: str
    resultados: dict
    grafica_b64: str
    conclusion: str
    validacion_ok: bool
    reintentos: int


# =====================================================================
# Utilidades
# =====================================================================
def _make_llm() -> ChatGoogleGenerativeAI:
    key = os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError(
            "GOOGLE_API_KEY no está definida.\n"
            "Exporta tu key de Google AI Studio:\n"
            "  export GOOGLE_API_KEY='tu_key_aqui'"
        )
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    return ChatGoogleGenerativeAI(model=model, temperature=0)


def _parse_tool_content(content) -> dict:
    """Convierte el content de un ToolMessage (str o dict) en dict."""
    if isinstance(content, dict):
        return content
    if isinstance(content, str):
        for parser in (json.loads, ast.literal_eval):
            try:
                val = parser(content)
                if isinstance(val, dict):
                    return val
            except (ValueError, SyntaxError):
                continue
    return {}


def _ultimo_humano(messages: list) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return m.content
    return ""


def _mape(observado: float, predicho: float) -> float:
    denom = abs(observado) if observado else 1e-6
    return abs(predicho - observado) / denom * 100


# =====================================================================
# Nodos
# =====================================================================
def nodo_analista(state: AgentState) -> dict:
    """Clasifica la intención del usuario."""
    llm = _make_llm()
    pregunta = _ultimo_humano(state["messages"])
    resp = llm.invoke([
        SystemMessage(content=ANALISTA_PROMPT),
        HumanMessage(content=pregunta),
    ])
    texto = resp.content.strip().lower()
    intencion = next((i for i in INTENCIONES_VALIDAS if i in texto), "explicacion")
    logger.info("[Analista] intención: %s", intencion)
    return {"intencion": intencion}


def nodo_modelador(state: AgentState) -> dict:
    """Decide qué tools invocar y con qué argumentos."""
    llm = _make_llm().bind_tools(TOOLS)
    sys_content = (
        MODELADOR_PROMPT
        + f"\n\nIntención detectada: {state.get('intencion', 'unknown')}."
    )
    if state.get("reintentos", 0) > 0:
        sys_content += (
            f"\n\n[Reintento {state['reintentos']}/{MAX_REINTENTOS}] La validación falló "
            "(MAPE > 20%). Reconsidera los parámetros y vuelve a llamar las tools."
        )
    resp = llm.invoke([SystemMessage(content=sys_content)] + state["messages"])
    logger.info("[Modelador] tool_calls: %s", [tc["name"] for tc in (resp.tool_calls or [])])
    return {"messages": [resp]}


# ToolNode ejecuta automáticamente las tools del último AIMessage
tool_node = ToolNode(TOOLS)


def nodo_interprete(state: AgentState) -> dict:
    """Recolecta resultados de las tools y redacta la conclusión."""
    resultados, grafica_b64 = {}, ""
    for m in state["messages"]:
        if isinstance(m, ToolMessage):
            d = _parse_tool_content(m.content)
            tool_name = getattr(m, "name", "tool")
            if "imagen_base64" in d:
                grafica_b64 = d["imagen_base64"]
            elif d:
                resultados[tool_name] = d

    llm = _make_llm()
    resp = llm.invoke([SystemMessage(content=INTERPRETE_PROMPT)] + state["messages"])
    logger.info("[Intérprete] conclusión: %d chars", len(resp.content))
    return {
        "messages": [resp],
        "resultados": resultados,
        "grafica_b64": grafica_b64,
        "conclusion": resp.content,
    }


def nodo_validador(state: AgentState) -> dict:
    """Validación determinista contra el piloto del Avance 2 + veredicto MAPE ≤ 20%."""
    resultados = state.get("resultados", {})
    piloto_rssi = sim.MEDICIONES_PILOTO["rssi_todas_dbm"]["mean"]   # −72 dBm
    piloto_perdida = 6.8  # % franja Alta

    lineas, mapes = [], []

    # Validar Path Loss si hay resultado
    pl = resultados.get("run_path_loss")
    if pl and "rssi_medio" in pl:
        m = _mape(piloto_rssi, pl["rssi_medio"])
        mapes.append(m)
        lineas.append(
            f"RSSI: modelo={pl['rssi_medio']:.1f} dBm vs piloto={piloto_rssi} dBm → MAPE={m:.1f}%"
        )

    # Validar DES (solo franja Alta es comparable al piloto)
    des = resultados.get("run_des")
    if des and "pct_bloqueo" in des and des.get("franja") == "Alta":
        m = _mape(piloto_perdida, des["pct_bloqueo"] * 100)
        mapes.append(m)
        lineas.append(
            f"Bloqueo: modelo={des['pct_bloqueo']*100:.1f}% vs piloto={piloto_perdida}% → MAPE={m:.1f}%"
        )

    if mapes:
        ok = all(x <= 20 for x in mapes)
        veredicto = "✓ válido (MAPE ≤ 20%)" if ok else "✗ fuera de criterio (MAPE > 20%)"
        detalle = " | ".join(lineas)
        msg = f"[Validador] {veredicto} — {detalle}"
    else:
        ok = True
        msg = "[Validador] Sin métricas directamente comparables al piloto (p.ej. respuesta teórica)."

    logger.info(msg)
    conclusion_final = state.get("conclusion", "") + "\n\n" + msg
    return {"validacion_ok": ok, "conclusion": conclusion_final}


def nodo_incrementar_reintento(state: AgentState) -> dict:
    return {"reintentos": state.get("reintentos", 0) + 1}


# =====================================================================
# Edges condicionales
# =====================================================================
def ruta_modelador(state: AgentState) -> str:
    """Tras el modelador: si hay tool_calls → ejecutar tools; si no → intérprete."""
    ultimo = state["messages"][-1]
    if isinstance(ultimo, AIMessage) and getattr(ultimo, "tool_calls", None):
        return "tools"
    return "interprete"


def ruta_validador(state: AgentState) -> str:
    """Tras el validador: reintento si falló y hay margen; si no → fin."""
    if not state.get("validacion_ok", True) and state.get("reintentos", 0) < MAX_REINTENTOS:
        return "reintentar"
    return "fin"


# =====================================================================
# Construcción del grafo
# =====================================================================
#
# FLUJO GENERAL DEL GRAFO (todas las intenciones)
# ================================================
#
#   START
#     │
#     ▼
#   analista ──────── clasifica la intención del usuario en una de:
#     │                path_loss | des | sensibilidad | validacion |
#     │                explicacion | what_if
#     ▼
#   modelador ──────── decide qué tools invocar y con qué args.
#     │                Para "explicacion" responde sin tools → salta a intérprete.
#     │
#     ├─[tool_calls]──▶ tools (ToolNode) ──▶ intérprete
#     │                  Ejecuta run_path_loss / run_des /
#     │                  run_sensitivity / generate_plots.
#     └─[sin tools]───▶ intérprete
#                        │
#                        ▼
#                      validador ──── calcula MAPE vs mediciones piloto (Avance 2):
#                        │              • RSSI modelo vs −72 dBm
#                        │              • %bloqueo franja Alta vs 6.8%
#                        │           Emite veredicto ✓/✗ y lo añade a conclusion.
#                        │
#                        ├─[MAPE>20% y reintentos<2]──▶ reintento ──▶ modelador
#                        │                               (incrementa contador,
#                        │                                pasa contexto del fallo)
#                        └─[MAPE≤20% o reintentos≥2]──▶ END
#
# ESTADO (AgentState)
# ═══════════════════
#   messages      : historial completo de la conversación (acumulativo).
#   intencion     : etiqueta asignada por el analista.
#   resultados    : dict {nombre_tool: dict_resultado} del último ciclo.
#   grafica_b64   : PNG serializado en base64 (vacío si no hubo gráfica).
#   conclusion    : texto final del intérprete + veredicto del validador.
#   validacion_ok : True si MAPE ≤ 20% (o sin métricas comparables).
#   reintentos    : contador de vueltas modelador→validador (máx MAX_REINTENTOS).
#
def construir_app():
    g = StateGraph(AgentState)

    g.add_node("analista", nodo_analista)
    g.add_node("modelador", nodo_modelador)
    g.add_node("tools", tool_node)
    g.add_node("interprete", nodo_interprete)
    g.add_node("validador", nodo_validador)
    g.add_node("reintento", nodo_incrementar_reintento)

    g.add_edge(START, "analista")
    g.add_edge("analista", "modelador")
    g.add_conditional_edges(
        "modelador", ruta_modelador,
        {"tools": "tools", "interprete": "interprete"}
    )
    g.add_edge("tools", "interprete")
    g.add_edge("interprete", "validador")
    g.add_conditional_edges(
        "validador", ruta_validador,
        {"reintentar": "reintento", "fin": END}
    )
    g.add_edge("reintento", "modelador")

    return g.compile()


app = construir_app()


# =====================================================================
# Prueba rápida (requiere GOOGLE_API_KEY)
# =====================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    pregunta = "¿Cuál es el RSSI esperado a 15 metros en la banda 5 GHz?"
    estado = app.invoke({
        "messages": [HumanMessage(content=pregunta)],
        "reintentos": 0,
    })
    print("\n" + "=" * 70)
    print(estado["conclusion"])
