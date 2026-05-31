"""
sim_loader — Carga segura del simulador `simulacion_wifi_unal.py` sin modificarlo.

El simulador fue escrito para un entorno Linux con rutas absolutas
(`/mnt/user-data/...`, `/home/claude/...`) y ejecuta `os.makedirs(...)` y
`import matplotlib.pyplot` **al importarse**. Importarlo tal cual en macOS lanzaría
`PermissionError`. Este módulo es el único punto autorizado para importarlo:

  1. Fuerza el backend `Agg` de Matplotlib (sin display) antes del import.
  2. Neutraliza temporalmente `os.makedirs` para que el `makedirs` de import-time
     no falle intentando crear `/home/claude/proyecto/figuras`.
  3. Tras importar, redirige `sim.RUTA_CSV` al dataset local.

Además expone cachés perezosas para no releer el dataset ni recalibrar el modelo
en cada llamada de las tools.
"""
import os
import logging

import matplotlib

matplotlib.use("Agg")  # backend sin display, antes de que el simulador importe pyplot

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Import blindado del simulador
# ---------------------------------------------------------------------------
_real_makedirs = os.makedirs
os.makedirs = lambda *a, **k: None  # no-op solo durante el import del simulador
try:
    import simulacion_wifi_unal as sim
finally:
    os.makedirs = _real_makedirs

# Redirige la ruta del dataset al archivo local
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sim.RUTA_CSV = os.path.join(_BASE_DIR, "wifi_history_sintetico.csv")

# ---------------------------------------------------------------------------
# Cachés perezosas
# ---------------------------------------------------------------------------
_df_cache = None
_params_serv_cache = None
_pathloss_cache: dict = {}

# PL(d0=1m) por banda: 5 GHz tiene mayor frecuencia → mayor pérdida a d0
_PL_D0 = {"2.4 GHz": 40.0, "5 GHz": 46.0}
_DIST_MEDIA_M = 8.0  # distancia media del edificio usada en la calibración


def get_df():
    """Carga el dataset una sola vez (cacheado)."""
    global _df_cache
    if _df_cache is None:
        _df_cache = sim.cargar_datos()
        logger.info("Dataset cargado: %d observaciones", len(_df_cache))
    return _df_cache


def get_params_serv():
    """
    Deriva los parámetros lognormales del tiempo de servicio (sección 6.1 del
    simulador) y los cachea. Replica: t_serv = (25·8)/(dl+ε)/60 → ajuste lognorm.
    """
    global _params_serv_cache
    if _params_serv_cache is None:
        df = get_df().copy()
        df["t_servicio_min"] = (25 * 8) / (df["download_mbps"] + 1e-3) / 60
        fit = sim.ajustar_distribuciones(df["t_servicio_min"])
        params = fit[fit["dist"] == "lognorm"]["params"].iloc[0]
        _params_serv_cache = tuple(params)
        logger.info("Params servicio lognorm: %s", _params_serv_cache)
    return _params_serv_cache


def get_pathloss(banda: str):
    """
    Devuelve un PathLossModel calibrado para la banda dada (cacheado).
    Reproduce la calibración de la sección 6.2 del simulador.
    """
    bandas_validas = list(_PL_D0)
    if banda not in _PL_D0:
        raise ValueError(f"Banda '{banda}' inválida. Use: {bandas_validas}")
    if banda not in _pathloss_cache:
        df = get_df()
        modelo = sim.PathLossModel(P_tx_dbm=20, d0=1.0, PL_d0=_PL_D0[banda])
        rssi = df[df["band"] == banda]["rssi_dbm"]
        modelo.calibrar_por_rssi(rssi, distancia_implícita=_DIST_MEDIA_M)
        _pathloss_cache[banda] = modelo
        logger.info(
            "PathLoss %s calibrado: n=%.3f sigma=%.3f", banda, modelo.n, modelo.sigma
        )
    return _pathloss_cache[banda]
