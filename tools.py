"""
tools.py — Herramientas LangChain que envuelven el simulador WiFi 401.

Cada @tool importa el simulador a través de sim_loader (carga blindada + cachés),
devuelve un dict serializable y captura excepciones como {"error": str(e)}.
Por comparabilidad respetan SEED = 42 salvo que se pida variabilidad explícita.

Smoke test aislado (sin LLM):
    .venv/bin/python tools.py
"""
import io
import base64
import logging
from typing import List

import numpy as np
from langchain_core.tools import tool

import sim_loader
from sim_loader import sim

logger = logging.getLogger(__name__)

# Tasas de llegada por franja (calibradas sección 6.3 del simulador)
LAMBDA_POR_FRANJA = {"Alta": 30, "Media": 18, "Baja": 8}
UMBRAL_DBM = -67  # umbral de buena cobertura usado en el proyecto


# =====================================================================
# 1. PATH LOSS
# =====================================================================
@tool
def run_path_loss(
    banda: str,
    distancia_m: float,
    atenuacion_adicional_db: float = 0.0,
    n_muestras: int = 2000,
) -> dict:
    """Predice RSSI y probabilidad de cobertura para una banda y distancia dadas.

    Argumentos:
      banda: "2.4 GHz" o "5 GHz"
      distancia_m: distancia al AP en metros
      atenuacion_adicional_db: atenuación extra (p.ej. -14 dB para liberar gabinete)
      n_muestras: muestras Monte Carlo del shadowing

    Devuelve: rssi_medio (dBm), std, p_cobertura_67 = P(RSSI >= -67 dBm), n, sigma.
    """
    try:
        modelo = sim_loader.get_pathloss(banda)
        rng = np.random.default_rng(sim.SEED)
        muestras = modelo.predecir_rssi(
            d=distancia_m,
            n_muestras=n_muestras,
            atenuacion_adicional_db=atenuacion_adicional_db,
            rng=rng,
        )
        return {
            "banda": banda,
            "distancia_m": distancia_m,
            "rssi_medio": float(np.mean(muestras)),
            "std": float(np.std(muestras)),
            "p_cobertura_67": float(np.mean(muestras >= UMBRAL_DBM)),
            "n": float(modelo.n),
            "sigma": float(modelo.sigma),
        }
    except Exception as e:
        logger.exception("run_path_loss falló")
        return {"error": str(e)}


# =====================================================================
# 2. DES
# =====================================================================
@tool
def run_des(
    franja: str,
    lambda_override: float = None,
    capacidad_k: int = 15,
    p_col_base: float = 0.03,
    duracion_min: int = 180,
) -> dict:
    """Corre la simulación DES (M/G/c + back-off CSMA/CA) para una franja horaria.

    Argumentos:
      franja: "Alta", "Media" o "Baja" (fija lambda; ignorado si lambda_override != None)
      lambda_override: llegadas/min (sobreescribe franja)
      capacidad_k: sesiones simultáneas del AP
      p_col_base: probabilidad base de colisión CSMA/CA
      duracion_min: duración simulada en minutos

    Devuelve: atendidos, bloqueos, tiempo_sistema_medio, tiempo_cola_medio,
              long_cola_media, long_cola_max, pct_bloqueo.
    """
    try:
        if lambda_override is not None:
            lam = float(lambda_override)
        elif franja in LAMBDA_POR_FRANJA:
            lam = float(LAMBDA_POR_FRANJA[franja])
        else:
            return {"error": f"Franja '{franja}' inválida. Use {list(LAMBDA_POR_FRANJA)} o lambda_override."}
        s = sim.SimulacionDES(
            lambda_llegadas=lam,
            params_servicio=sim_loader.get_params_serv(),
            capacidad_ap=capacidad_k,
            prob_colision_base=p_col_base,
            backoff_medio=0.05,
            duracion_min=duracion_min,
        )
        resumen = s.correr()
        resumen.update({"franja": franja, "lambda": lam, "K": capacidad_k, "p_col_base": p_col_base})
        return resumen
    except Exception as e:
        logger.exception("run_des falló")
        return {"error": str(e)}


# =====================================================================
# 3. SENSIBILIDAD
# =====================================================================
@tool
def run_sensitivity(parametro: str, valores: List[float]) -> dict:
    """Barre un parámetro ('lambda' o 'K') y devuelve tabla de sensibilidad DES.

    Para cada valor corre el DES en franja Alta (lam=30, K=15 como base) y registra
    las métricas de cola. 'K' se interpreta como capacidad_k, 'lambda' como llegadas/min.
    """
    try:
        param = parametro.strip().lower()
        if param not in ("lambda", "k"):
            return {"error": "parametro debe ser 'lambda' o 'K'."}
        params_serv = sim_loader.get_params_serv()
        tabla = []
        for v in valores:
            lam = float(v) if param == "lambda" else float(LAMBDA_POR_FRANJA["Alta"])
            k = 15 if param == "lambda" else int(v)
            s = sim.SimulacionDES(
                lambda_llegadas=lam,
                params_servicio=params_serv,
                capacidad_ap=k,
                prob_colision_base=0.03,
                backoff_medio=0.05,
                duracion_min=180,
            )
            r = s.correr()
            tabla.append({parametro: v, **r})
        return {"parametro": parametro, "tabla": tabla}
    except Exception as e:
        logger.exception("run_sensitivity falló")
        return {"error": str(e)}


# =====================================================================
# 4. GRÁFICAS
# =====================================================================
def _fig_to_b64(fig) -> str:
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


@tool
def generate_plots(tipo: str, datos: str) -> dict:
    """Genera una figura Matplotlib y la devuelve como PNG en base64.

    tipo y datos (JSON string) esperados:
      "cobertura"   → '{"banda": "2.4 GHz", "atenuacion_adicional_db": 0.0}'
      "sensibilidad"→ '{"tabla": [...], "parametro": "lambda"}'
      "escenarios"  → '{"tabla": [{"Escenario":"...", "%_Bloqueo":5.0, "%_Cobertura":80.0}]}'

    Devuelve: {"tipo": ..., "imagen_base64": ...}
    """
    import json
    import matplotlib.pyplot as plt

    try:
        datos = json.loads(datos) if isinstance(datos, str) else datos
        if tipo == "cobertura":
            banda = datos.get("banda", "2.4 GHz")
            atten = float(datos.get("atenuacion_adicional_db", 0.0))
            modelo = sim_loader.get_pathloss(banda)
            d_grid = np.linspace(1, 30, 60)
            probs = modelo.predecir_cobertura(d_grid, atenuacion_adicional_db=atten, umbral_dbm=UMBRAL_DBM)
            fig, ax = plt.subplots()
            ax.plot(d_grid, probs)
            ax.axhline(0.67, ls="--", color="gray", label="meta 67%")
            ax.set_xlabel("Distancia (m)")
            ax.set_ylabel("P(RSSI ≥ -67 dBm)")
            ax.set_title(f"Cobertura — {banda} (Δatten={atten} dB)")
            ax.legend()

        elif tipo == "sensibilidad":
            tabla = datos["tabla"]
            param = datos.get("parametro", "lambda")
            x = [row[param] for row in tabla]
            fig, ax = plt.subplots()
            ax.plot(x, [r["pct_bloqueo"] * 100 for r in tabla], marker="o", label="% bloqueo")
            ax.plot(x, [r["tiempo_sistema_medio"] for r in tabla], marker="s", label="T_sistema (min)")
            ax.set_xlabel(param)
            ax.set_title(f"Sensibilidad — DES (franja Alta)")
            ax.legend()

        elif tipo == "escenarios":
            tabla = datos["tabla"]
            nombres = [r["Escenario"] for r in tabla]
            x = np.arange(len(nombres))
            fig, ax = plt.subplots(figsize=(9, 4.5))
            ax.bar(x - 0.2, [r["%_Bloqueo"] for r in tabla], width=0.4, label="% Bloqueo")
            ax.bar(x + 0.2, [r["%_Cobertura"] for r in tabla], width=0.4, label="% Cobertura")
            ax.set_xticks(x)
            ax.set_xticklabels(nombres, rotation=20, ha="right")
            ax.set_title("Escenarios what-if — Comparación")
            ax.legend()

        else:
            return {"error": f"tipo '{tipo}' no soportado. Use: cobertura | sensibilidad | escenarios"}

        return {"tipo": tipo, "imagen_base64": _fig_to_b64(fig)}

    except Exception as e:
        logger.exception("generate_plots falló")
        return {"error": str(e)}


# Lista para bind_tools / ToolNode
TOOLS = [run_path_loss, run_des, run_sensitivity, generate_plots]


# =====================================================================
# SMOKE TEST (sin LLM)
# =====================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=" * 60)
    print("SMOKE TEST — tools.py")
    print("=" * 60)

    print("\n[1] run_path_loss  banda=5 GHz  d=15 m")
    r = run_path_loss.invoke({"banda": "5 GHz", "distancia_m": 15.0})
    print(r)

    print("\n[2] run_path_loss  banda=2.4 GHz  d=8 m  atten=-14 dB")
    r = run_path_loss.invoke({"banda": "2.4 GHz", "distancia_m": 8.0, "atenuacion_adicional_db": -14.0})
    print(r)

    print("\n[3] run_des  franja=Alta")
    r = run_des.invoke({"franja": "Alta"})
    print(r)

    print("\n[4] run_des  franja=Media  K=25  p_col=0.01")
    r = run_des.invoke({"franja": "Media", "capacidad_k": 25, "p_col_base": 0.01})
    print(r)

    print("\n[5] run_sensitivity  parametro=lambda  valores=[10,20,30,40,60]")
    r = run_sensitivity.invoke({"parametro": "lambda", "valores": [10, 20, 30, 40, 60]})
    print({k: (v if k != "tabla" else f"[{len(v)} filas]") for k, v in r.items()})

    print("\n[6] generate_plots  tipo=cobertura  banda=2.4 GHz")
    r = generate_plots.invoke({"tipo": "cobertura", "datos": '{"banda": "2.4 GHz"}'})
    if "error" in r:
        print("ERROR:", r)
    else:
        print(f"  imagen_base64: {r['imagen_base64'][:40]}...  ({len(r['imagen_base64'])} chars)")

    print("\n✓ Todos los smoke tests completados.")
