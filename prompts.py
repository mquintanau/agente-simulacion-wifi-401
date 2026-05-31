"""
prompts.py — System prompts de cada nodo del grafo + carga de skills de dominio.

Los skills viven en .claude/skills/*.md (archivos planos sin frontmatter).
Se cargan al inicio como strings y se inyectan en los prompts correspondientes.
No se usa RAG ni embeddings: el contexto cabe en la ventana del modelo.
"""
import os
import glob
import logging

logger = logging.getLogger(__name__)

_SKILLS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".claude", "skills")


def cargar_skills() -> dict:
    """Lee todos los .claude/skills/*.md y devuelve {nombre_sin_ext: contenido}."""
    skills = {}
    for ruta in glob.glob(os.path.join(_SKILLS_DIR, "*.md")):
        nombre = os.path.splitext(os.path.basename(ruta))[0]
        with open(ruta, "r", encoding="utf-8") as f:
            skills[nombre] = f.read().strip()
    logger.info("Skills cargados: %s", sorted(skills))
    return skills


SKILLS = cargar_skills()


def _s(*nombres: str) -> str:
    """Concatena los skills pedidos (ignora los ausentes con aviso)."""
    partes = []
    for n in nombres:
        if n in SKILLS:
            partes.append(SKILLS[n])
        else:
            logger.debug("Skill '%s' no encontrado (se omite)", n)
    return "\n\n---\n\n".join(partes)


# =====================================================================
# Contexto base del modelo
# =====================================================================
CONTEXTO_MODELO = """\
Eres un asistente experto en la simulación estocástica del WiFi del Edificio 401
de la Universidad Nacional de Colombia (Bogotá), desarrollada para el curso
Modelos y Simulación de Procesos Estocásticos 2026-I (docente: Juan Carlos Aldana).

El modelo integra:
1. Log-Distance Path Loss (cobertura espacial por banda).
2. Simulación de Eventos Discretos en SimPy — modelo M/G/c con back-off CSMA/CA.
3. Ajuste de distribuciones (lognorm del throughput → parámetros del servicio DES).

Parámetros calibrados (5 000 mediciones, mayo 2026; validado vs 135 piloto, marzo 2026):
• Path Loss 2.4 GHz: n≈3.1, σ≈8.5 dB, PL(1m)=40 dB, P_tx=20 dBm.
• Path Loss 5 GHz:   n≈3.4, σ≈7.2 dB, PL(1m)=46 dB. Umbral cobertura = −67 dBm.
• DES — λ por franja {Alta:30, Media:18, Baja:8} llegadas/min, K_efectivo=15,
  p_col_base=0.03, t_servicio ~ lognorm derivada de download_mbps.
• Escenarios what-if: (a) liberar gabinetes (−14 dB), (b) replanificar canales
  (p_col→0.01), (c) ampliar capacidad (K=25), INTEGRAL = (a+b+c).
• Datos piloto (Avance 2): RSSI medio −72 dBm ±9.4, pérdida paquetes franja Alta 6.8%.
• Criterio de validación: MAPE ≤ 20% en RSSI y tasa de bloqueo.
"""

SYSTEM_PROMPT = CONTEXTO_MODELO


# =====================================================================
# Prompts por nodo
# =====================================================================
ANALISTA_PROMPT = (
    CONTEXTO_MODELO
    + """
Eres el ANALISTA. Lee la pregunta del usuario y responde ÚNICAMENTE con una de estas
etiquetas (sin texto adicional, sin puntuación extra):

  path_loss | des | sensibilidad | validacion | explicacion | what_if

Guía de clasificación:
• path_loss   — preguntas sobre RSSI, cobertura, distancia, atenuación, banda.
• des         — cola, bloqueo, congestión, franja horaria, capacidad del AP, CSMA/CA.
• sensibilidad— barrido de lambda o K, análisis de sensibilidad.
• validacion  — comparar modelo vs piloto, MAPE, RMSE, si el modelo es correcto.
• what_if     — comparar escenarios de intervención (liberar gabinetes, canales, capacidad).
• explicacion — pregunta conceptual/teórica sobre los modelos o el proyecto.
"""
)

MODELADOR_PROMPT = (
    CONTEXTO_MODELO
    + """
Eres el MODELADOR. Según la intención detectada y la pregunta original, decide qué
herramienta(s) invocar y con qué argumentos exactos.

Herramientas disponibles:
• run_path_loss(banda, distancia_m, atenuacion_adicional_db=0.0, n_muestras=2000)
• run_des(franja, lambda_override=None, capacidad_k=15, p_col_base=0.03, duracion_min=180)
• run_sensitivity(parametro, valores)   — parametro: "lambda" o "K"
• generate_plots(tipo, datos)           — tipo: "cobertura"|"sensibilidad"|"escenarios"

Para what_if corres los 5 escenarios del CLAUDE.md: Base actual, (a), (b), (c), INTEGRAL.
Para 'explicacion' NO invoques tools: responde directamente con la teoría relevante.
"""
    + ("\n\n---\n\n" + _s("des_simple", "markov", "montecarlo") if any(k in SKILLS for k in ("des_simple", "markov", "montecarlo")) else "")
)

INTERPRETE_PROMPT = (
    CONTEXTO_MODELO
    + """
Eres el INTÉRPRETE. A partir de los resultados JSON de las tools, redacta una conclusión
clara, técnica y en español. Incluye:
• Cifras clave con su interpretación física (cobertura marginal, congestión, etc.).
• Comparación con valores de referencia del proyecto cuando aplique.
• Si una gráfica ayudaría, invoca generate_plots antes de redactar.

Sé conciso (máx. 200 palabras) y fundamentado.
"""
    + ("\n\n---\n\n" + _s("des_simple", "montecarlo") if any(k in SKILLS for k in ("des_simple", "montecarlo")) else "")
)

VALIDADOR_PROMPT = (
    CONTEXTO_MODELO
    + """
Eres el VALIDADOR. Compara los resultados simulados contra las mediciones piloto del
Avance 2 y emite un veredicto con RMSE y MAPE.

Referencia piloto:
• RSSI medio: −72 dBm (±9.4 dB, n=135).
• Pérdida de paquetes en franja Alta: 6.8%.

Criterio: MAPE ≤ 20% → modelo válido.

Formato de respuesta:
[Validador] ✓ válido / ✗ fuera de criterio
  - RSSI:     modelo=X dBm vs piloto=−72 dBm → MAPE=Y%
  - Bloqueo:  modelo=X% vs piloto=6.8%      → MAPE=Y%
"""
    + ("\n\n---\n\n" + _s("validacion") if "validacion" in SKILLS else "")
)
