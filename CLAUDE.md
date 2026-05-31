# CLAUDE.md — Agente de Simulación WiFi 401 (UN Bogotá)

## Propósito del proyecto

Implementar un sistema multiagente basado en **LangGraph** que orqueste la simulación
estocástica híbrida (Path Loss + DES SimPy) del WiFi del Edificio 401 de la
Universidad Nacional de Colombia. El agente debe poder responder preguntas sobre el
modelo, ejecutar experimentos what-if, generar gráficas automáticamente y redactar
conclusiones en lenguaje natural — todo a partir del código de simulación ya validado.

Este sistema es el entregable de IA Generativa para la evaluación final del curso
**Modelos y Simulación de Procesos Estocásticos 2026-I** (docente: Juan Carlos Aldana).

---

## Contexto del modelo subyacente

El simulador (`simulacion_wifi_unal.py`) integra tres modelos estocásticos:

| Modelo | Clase / función | Salida principal |
|---|---|---|
| Log-Distance Path Loss | `PathLossModel` | RSSI(d), P(RSSI ≥ umbral) |
| Sim. Eventos Discretos | `SimulacionDES` | bloqueo, T_cola, long. cola |
| Ajuste de distribuciones | `ajustar_distribuciones()` | AIC, BIC, KS por distribución |

**Calibración:** 5 000 mediciones, mayo 2026, Edificio 401.  
**Validación:** 135 mediciones piloto, marzo 2026 (MAPE ≤ 20% en RSSI y congestión).  
**Dataset:** `wifi_history_sintetico.csv` (columnas: timestamp, band, rssi_dbm,
download_mbps, upload_mbps, ping_ms, signal_quality_pct).

Parámetros calibrados relevantes:

```python
# Path Loss — 2.4 GHz
n_24    = ~3.1      # exponente (interiores con muros, Rappaport 2002)
sigma_24 = ~8.5     # shadowing log-normal (dB)

# Path Loss — 5 GHz
n_5     = ~3.4
sigma_5  = ~7.2

# DES
LAMBDA  = {'Alta': 30, 'Media': 18, 'Baja': 8}   # llegadas/min por franja
K_efectivo = 15      # sesiones simultáneas del AP
p_col_base = 0.03    # prob. base colisión CSMA/CA
params_serv = (shape, loc, scale)   # lognormal ajustada a t_servicio_min

# Escenarios what-if
escenarios = {
    'Base actual':      {'gabinete_db':  0, 'p_col': 0.03, 'K': 15},
    '(a) Solo liberar': {'gabinete_db':-14, 'p_col': 0.03, 'K': 15},
    '(b) Solo canales': {'gabinete_db':  0, 'p_col': 0.01, 'K': 15},
    '(c) Solo capac.':  {'gabinete_db':  0, 'p_col': 0.03, 'K': 25},
    'INTEGRAL (a+b+c)': {'gabinete_db':-14, 'p_col': 0.01, 'K': 25},
}
```

---

## Arquitectura objetivo

```
wifi_agent/
├── CLAUDE.md                        ← este archivo
├── simulacion_wifi_unal.py          ← simulador original (NO modificar)
├── wifi_history_sintetico.csv       ← dataset (NO modificar)
│
├── .claude/skills/                  ← conocimiento del dominio en markdown
│   ├── markov.md
│   ├── montecarlo.md
│   ├── des_simple.md
│   └── validacion.md
│
├── sim_loader.py               ← import blindado del simulador + cachés
├── tools.py                    ← funciones @tool que envuelven el simulador
├── prompts.py                  ← system prompts de cada nodo del grafo
├── agent.py                    ← grafo LangGraph (StateGraph)
├── main.py                     ← CLI interactivo (punto de entrada)
└── requirements.txt
```

---

## Plan de implementación

### Fase 1 — `tools.py`

Crear cuatro herramientas LangChain (`@tool`) que importen y llamen directamente
las clases del simulador. Cada tool debe:
- Aceptar parámetros tipados con Pydantic o type hints simples.
- Devolver un `dict` serializable con los resultados numéricos.
- Capturar excepciones y devolverlas como `{"error": str(e)}`.

Herramientas requeridas:

```python
@tool
def run_path_loss(banda: str, distancia_m: float,
                  atenuacion_adicional_db: float = 0.0,
                  n_muestras: int = 2000) -> dict:
    """Predice RSSI y probabilidad de cobertura para una banda y distancia dadas."""

@tool
def run_des(franja: str, lambda_override: float = None,
            capacidad_k: int = 15, p_col_base: float = 0.03,
            duracion_min: int = 180) -> dict:
    """Corre la simulación DES para una franja horaria y devuelve métricas de cola."""

@tool
def run_sensitivity(parametro: str, valores: list[float]) -> dict:
    """Barre un parámetro (lambda o K) y devuelve tabla de sensibilidad."""

@tool
def generate_plots(tipo: str, datos: dict) -> dict:
    """Genera una figura Matplotlib, la serializa en base64 y devuelve la cadena."""
```

**Restricción importante:** `run_path_loss` y `run_des` deben cargar el dataset
(`cargar_datos()`) solo si aún no fue cargado — usar una variable global `_df_cache`
para evitar releerlo en cada llamada.

### Fase 2 — `prompts.py`

Definir un `SYSTEM_PROMPT` base con el contexto del proyecto (parámetros calibrados,
dataset, restricciones del modelo) y prompts especializados para cada nodo:

- `ANALISTA_PROMPT` — clasifica la intención del usuario en una de:
  `["path_loss", "des", "sensibilidad", "validacion", "explicacion", "what_if"]`
- `MODELADOR_PROMPT` — decide qué tool(s) invocar y con qué argumentos.
- `INTERPRETE_PROMPT` — redacta la conclusión en lenguaje natural a partir del JSON
  de resultados; cuando corresponda, solicita `generate_plots`.
- `VALIDADOR_PROMPT` — compara resultados con los datos piloto del Avance 2 y
  emite un veredicto de validación con RMSE y MAPE.

Todos los prompts deben incluir la sección de contexto del modelo (parámetros
calibrados) y las instrucciones del skill correspondiente.

### Fase 3 — `agent.py`

Implementar el `StateGraph` de LangGraph con el siguiente esquema de estado:

```python
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    intencion: str          # clasificada por el Analista
    resultados: dict        # JSON de salida de las tools
    grafica_b64: str        # figura serializada (puede estar vacía)
    conclusion: str         # texto final del Intérprete
    validacion_ok: bool     # True si MAPE ≤ 20%
```

Nodos del grafo (en orden):

```
usuario → analista → modelador → [tools] → interprete → validador → fin
                         ↑__________________________|
                         (reintento si validacion_ok = False, max 2 veces)
```

El edge condicional entre `validador` y `modelador` (reintento) debe activarse
solo si `validacion_ok = False` y el contador de reintentos < 2.

Usar `ToolNode` de `langgraph.prebuilt` para ejecutar las tools automáticamente.

### Fase 4 — `main.py`

CLI interactivo con `rich` (si disponible) o `print` simple:
- Bucle `while True` que lee input del usuario.
- Invoca `app.invoke({"messages": [HumanMessage(content=user_input)]})`.
- Imprime `state["conclusion"]` y, si hay gráfica, la guarda como PNG en `/tmp/`.
- Comandos especiales: `exit`, `reset` (limpia historial), `escenarios` (corre
  todos los what-if automáticamente).

### Fase 5 — `requirements.txt`

```
langchain-anthropic>=0.3
langgraph>=0.2
langchain-core>=0.3
anthropic>=0.40
numpy>=1.26
pandas>=2.2
scipy>=1.13
simpy>=4.1
matplotlib>=3.9
rich>=13.0
```

---

## Convenciones de código

- **Lenguaje:** Python 3.12.
- **LLM:** `ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL","gemini-2.5-flash"))`.
  La API key se lee de la variable de entorno `GOOGLE_API_KEY` (Google AI Studio).
  No hardcodear credenciales. El modelo se puede sobreescribir con `export GEMINI_MODEL=...`.
- **Imports del simulador:** usar `importlib` o import directo si el archivo está
  en el mismo directorio. No refactorizar `simulacion_wifi_unal.py`.
- **Logging:** usar `logging.getLogger(__name__)` en cada módulo. Nivel `INFO`
  por defecto, `DEBUG` con flag `--verbose`.
- **Tipos:** usar `TypedDict` y type hints en todas las funciones públicas.
- **Tests:** no requeridos en esta fase, pero las tools deben ser invocables de
  forma aislada (`python tools.py` debe correr un smoke test de cada función).

---

## Restricciones y decisiones de diseño

1. **No modificar** `simulacion_wifi_unal.py` ni `wifi_history_sintetico.csv`.
   El agente los importa/lee, no los transforma.
2. El simulador tiene `SEED = 42` global. Para comparabilidad, las tools deben
   respetar ese seed salvo que el usuario pida explícitamente variabilidad.
3. Las gráficas se generan con `matplotlib` backend `Agg` (sin display) y se
   serializan en base64 para que el agente pueda incluirlas en la respuesta sin
   depender de un servidor web.
4. El grafo LangGraph debe ser compilable y ejecutable **sin** servidor externo —
   todo corre en local.
5. Los skills (carpeta `skills/`) se cargan al inicio en `prompts.py` como strings
   y se inyectan en los system prompts correspondientes. No usar RAG ni embeddings
   en esta fase — el contexto cabe en la ventana del modelo.

---

## Criterios de éxito (para la evaluación)

| Criterio | Evidencia esperada |
|---|---|
| El agente ejecuta los 5 escenarios what-if | Tabla comparativa generada automáticamente |
| Las gráficas se producen sin intervención manual | Archivo PNG guardado en `/tmp/` |
| La validación MAPE ≤ 20% se verifica en cada corrida | Mensaje de validador con RMSE y MAPE |
| El agente explica la teoría cuando se le pregunta | Respuesta fundamentada en los skills |
| Las iteraciones del grafo son trazables | `langchain.debug = True` muestra el flujo |

---

## Ejemplo de interacción esperada

```
> ¿Cuál es el RSSI esperado a 15 metros en la banda 5 GHz?

[Analista] → intención: path_loss
[Modelador] → invoca run_path_loss(banda="5 GHz", distancia_m=15.0)
[Tool]      → {"rssi_medio": -74.3, "std": 7.2, "p_cobertura_67": 0.31}
[Intérprete]→ "A 15 m en 5 GHz el RSSI esperado es –74.3 dBm (σ=7.2 dB).
               Solo el 31% de las mediciones superarían el umbral de –67 dBm,
               lo que indica cobertura marginal a esa distancia. Esto es
               consistente con el mayor exponente de pérdida de 5 GHz (n≈3.4)
               respecto a 2.4 GHz (n≈3.1) en entornos de interior con muros."
[Validador] → MAPE RSSI = 1.8% ✓ (dentro del criterio ≤ 20%)
```