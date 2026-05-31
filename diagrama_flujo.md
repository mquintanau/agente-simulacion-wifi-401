# Diagrama de flujo — Agente WiFi 401

```mermaid
flowchart TD
    USER([👤 Usuario]) --> CLI

    subgraph CLI["main.py — CLI interactivo"]
        CMD{Comando\nespecial?}
        CMD -->|escenarios| ESC["_correr_escenarios()\ninyecta los 5 what-if"]
        CMD -->|pregunta libre| INV["app.invoke()"]
        ESC --> INV
    end

    INV --> ANALISTA

    subgraph GRAFO["Grafo LangGraph — agent.py"]
        ANALISTA["🔍 Analista\nClasifica intención"]
        ANALISTA -->|"path_loss | des | sensibilidad\nwhat_if | validacion | explicacion"| MODELADOR

        MODELADOR["🧠 Modelador\nDecide tools y argumentos"]
        MODELADOR -->|con tool_calls| TOOLS
        MODELADOR -->|"sin tools (explicacion)"| INTERPRETE

        subgraph TOOLS["🔧 ToolNode"]
            T1["run_path_loss\nRSSI y P(cobertura)\npor banda y distancia"]
            T2["run_des\nDES M/G/c CSMA/CA\npor franja horaria"]
            T3["run_sensitivity\nBarrido λ o K\nvs métricas de cola"]
            T4["generate_plots\nFigura Matplotlib\n→ PNG base64"]
        end

        TOOLS --> INTERPRETE
        INTERPRETE["✍️ Intérprete\nRedacta conclusión\nExtrae imagen base64"]
        INTERPRETE --> VALIDADOR

        VALIDADOR["✅ Validador\nMAPE vs piloto Avance 2\nRSSI: −72 dBm · Bloqueo Alta: 6.8%"]
        REINTENTAR["🔄 Reintento\nincrementa contador\npasa contexto del fallo"]

        VALIDADOR -->|"MAPE ≤ 20% ✓\no reintentos ≥ 2"| FIN([END])
        VALIDADOR -->|"MAPE > 20% ✗\ny reintentos < 2"| REINTENTAR
        REINTENTAR --> MODELADOR
    end

    FIN --> SALIDA

    subgraph SALIDA["main.py — Salida"]
        PRINT["Imprime conclusion\ncon rich / print"]
        PNG["Guarda PNG\n/tmp/wifi_*.png"]
    end
```

## Descripción de nodos

| Nodo | Rol |
|---|---|
| **Analista** | Clasifica la pregunta en una de 6 intenciones. Usa `ANALISTA_PROMPT`. |
| **Modelador** | Elige qué tools invocar y con qué argumentos. Usa `bind_tools(TOOLS)`. |
| **ToolNode** | Ejecuta automáticamente los `tool_calls` del modelador. |
| **Intérprete** | Lee los `ToolMessage` del estado, redacta la conclusión y extrae la gráfica. |
| **Validador** | Compara resultados contra el piloto del Avance 2 (MAPE ≤ 20%). Determinista. |
| **Reintento** | Incrementa el contador y devuelve el control al modelador (máx. 2 veces). |

## Flujo del comando `escenarios`

```
main.py → ESCENARIOS_MSG → Analista (what_if)
  → Modelador genera 6 tool_calls:
      run_des × 5  (Base / a / b / c / INTEGRAL)
      generate_plots(tipo="escenarios")
  → ToolNode ejecuta cada llamada
  → Intérprete redacta tabla comparativa + extrae PNG
  → Validador verifica MAPE del escenario Base actual
  → main.py guarda /tmp/escenarios_whatif.png
```
