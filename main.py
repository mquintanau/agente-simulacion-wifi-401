"""
main.py — CLI interactivo del agente WiFi 401.

Uso:
    .venv/bin/python main.py              # modo interactivo normal
    .venv/bin/python main.py --verbose    # traza el flujo LangGraph

Comandos especiales (escríbelos en el prompt):
    exit / quit   — sale del programa
    reset         — limpia el historial de mensajes
    escenarios    — ejecuta los 5 escenarios what-if automáticamente

Requiere:
    export GOOGLE_API_KEY='tu_key_de_google_ai_studio'
"""
import os
import sys
import base64
import logging
import argparse
from pathlib import Path

# ---------------------------------------------------------------------------
# Verbose flag (antes de importar langgraph/langchain para capturar todo)
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="CLI del agente WiFi 401")
parser.add_argument("--verbose", action="store_true", help="Activa trazas LangGraph")
args, _ = parser.parse_known_args()

if args.verbose:
    logging.basicConfig(level=logging.DEBUG)
    import langchain
    langchain.debug = True
else:
    logging.basicConfig(level=logging.WARNING)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Imports del agente (después de configurar logging)
# ---------------------------------------------------------------------------
from langchain_core.messages import HumanMessage
from agent import app

# ---------------------------------------------------------------------------
# Rich (opcional)
# ---------------------------------------------------------------------------
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.markdown import Markdown
    console = Console()

    def _print_header():
        console.print(Panel.fit(
            "[bold cyan]Agente WiFi 401 — Edificio 401, UN Bogotá[/bold cyan]\n"
            "Comandos especiales: [bold]exit[/bold] · [bold]reset[/bold] · [bold]escenarios[/bold]",
            border_style="cyan"
        ))

    def _print_user(texto: str):
        console.print(f"\n[bold blue]>[/bold blue] {texto}")

    def _print_respuesta(texto: str):
        console.print(Panel(Markdown(texto), title="[bold green]Agente[/bold green]", border_style="green"))

    def _print_error(texto: str):
        console.print(f"[bold red]Error:[/bold red] {texto}")

    def _print_info(texto: str):
        console.print(f"[dim]{texto}[/dim]")

except ImportError:
    def _print_header():
        print("=" * 70)
        print("Agente WiFi 401 — Edificio 401, UN Bogotá")
        print("Comandos: exit | reset | escenarios")
        print("=" * 70)

    def _print_user(texto: str):
        print(f"\n> {texto}")

    def _print_respuesta(texto: str):
        print("\n--- Agente ---")
        print(texto)
        print("-" * 50)

    def _print_error(texto: str):
        print(f"ERROR: {texto}")

    def _print_info(texto: str):
        print(texto)


# ---------------------------------------------------------------------------
# Guardar imagen base64 como PNG
# ---------------------------------------------------------------------------
def _guardar_png(b64: str, nombre: str = "wifi_plot") -> str:
    ruta = Path(f"/tmp/{nombre}.png")
    ruta.write_bytes(base64.b64decode(b64))
    return str(ruta)


# ---------------------------------------------------------------------------
# Ejecutar todos los escenarios what-if
# ---------------------------------------------------------------------------
#
# FLUJO DEL COMANDO `escenarios`
# ================================
#
# El usuario escribe "escenarios" en el CLI. Se dispara el siguiente recorrido
# por el grafo LangGraph (agent.py):
#
#   1. [main.py] _correr_escenarios()
#      Inyecta ESCENARIOS_MSG como HumanMessage y llama app.invoke().
#
#   2. [analista] Clasifica la intención → "what_if"
#      El prompt ANALISTA_PROMPT reconoce "comparar escenarios / intervenciones"
#      y retorna la etiqueta "what_if".
#
#   3. [modelador] Decide las llamadas a tools
#      Con intención=what_if, MODELADOR_PROMPT le indica al LLM que debe correr
#      los 5 escenarios definidos en el CLAUDE.md. El LLM genera 6 tool_calls:
#
#        run_des(franja="Alta", capacidad_k=15, p_col_base=0.03)          ← Base actual
#        run_des(franja="Alta", capacidad_k=15, p_col_base=0.03,
#                lambda_override=30)  + run_path_loss(banda="2.4 GHz",
#                distancia_m=8, atenuacion_adicional_db=-14)               ← (a) gabinetes
#        run_des(franja="Alta", capacidad_k=15, p_col_base=0.01)          ← (b) canales
#        run_des(franja="Alta", capacidad_k=25, p_col_base=0.03)          ← (c) capacidad
#        run_des(franja="Alta", capacidad_k=25, p_col_base=0.01)
#                + run_path_loss(..., atenuacion_adicional_db=-14)          ← INTEGRAL
#        generate_plots(tipo="escenarios", datos="{...}")                   ← gráfica
#
#      Parámetros fijos de cada escenario (sección 6.5 del simulador):
#        Base actual:      gabinete=0 dB, p_col=0.03, K=15
#        (a) Solo liberar: gabinete=−14 dB, p_col=0.03, K=15
#        (b) Solo canales: gabinete=0 dB, p_col=0.01, K=15
#        (c) Solo capac.:  gabinete=0 dB, p_col=0.03, K=25
#        INTEGRAL (a+b+c): gabinete=−14 dB, p_col=0.01, K=25
#
#   4. [ToolNode] Ejecuta cada tool_call en secuencia.
#      Cada resultado (dict) se adjunta al estado como ToolMessage.
#
#   5. [intérprete] Redacta la conclusión comparativa.
#      Lee todos los ToolMessages, extrae la imagen base64 de generate_plots
#      y la almacena en state["grafica_b64"], y redacta una tabla narrativa
#      con los ∆ de %_Bloqueo y %_Cobertura entre escenarios.
#
#   6. [validador] Verifica MAPE ≤ 20%.
#      Compara el resultado DES de franja Alta (Base actual) contra el piloto
#      (6.8% pérdida). Si MAPE > 20% y reintentos < 2, vuelve al modelador.
#      Si no, escribe el veredicto al final de state["conclusion"].
#
#   7. [main.py] _correr_escenarios() retorna.
#      Imprime state["conclusion"] y, si hay grafica_b64, decodifica el PNG
#      y lo guarda en /tmp/escenarios_whatif.png.
#
# ---------------------------------------------------------------------------

ESCENARIOS_MSG = (
    "Compara los 5 escenarios what-if del proyecto: Base actual, (a) solo liberar "
    "gabinetes (−14 dB), (b) solo replanificar canales (p_col→0.01), (c) solo ampliar "
    "capacidad (K=25), y INTEGRAL (a+b+c). Genera la tabla comparativa y la gráfica."
)


def _correr_escenarios(historial: list) -> list:
    _print_info("Corriendo los 5 escenarios what-if...")
    estado = app.invoke({
        "messages": historial + [HumanMessage(content=ESCENARIOS_MSG)],
        "reintentos": 0,
    })
    _print_respuesta(estado.get("conclusion", "Sin conclusión"))
    if estado.get("grafica_b64"):
        ruta = _guardar_png(estado["grafica_b64"], "escenarios_whatif")
        _print_info(f"📊 Gráfica guardada en: {ruta}")
    return estado["messages"]


# ---------------------------------------------------------------------------
# Bucle principal
# ---------------------------------------------------------------------------
def main():
    # Verificar API key antes de arrancar
    if not os.getenv("GOOGLE_API_KEY"):
        _print_error(
            "GOOGLE_API_KEY no está definida.\n"
            "Exporta tu key de Google AI Studio:\n"
            "  export GOOGLE_API_KEY='tu_key_aqui'"
        )
        sys.exit(1)

    _print_header()

    historial: list = []

    while True:
        try:
            entrada = input("\n[WiFi-401] > ").strip()
        except (EOFError, KeyboardInterrupt):
            _print_info("\n¡Hasta luego!")
            break

        if not entrada:
            continue

        # Comandos especiales
        cmd = entrada.lower()
        if cmd in ("exit", "quit", "salir"):
            _print_info("¡Hasta luego!")
            break

        if cmd == "reset":
            historial = []
            _print_info("Historial limpiado.")
            continue

        if cmd == "escenarios":
            historial = _correr_escenarios(historial)
            continue

        # Pregunta normal
        _print_user(entrada)
        try:
            estado = app.invoke({
                "messages": historial + [HumanMessage(content=entrada)],
                "reintentos": 0,
            })
            conclusion = estado.get("conclusion", "")
            _print_respuesta(conclusion)

            # Guardar gráfica si la hay
            if estado.get("grafica_b64"):
                nombre = "wifi_" + entrada[:20].replace(" ", "_").lower()
                ruta = _guardar_png(estado["grafica_b64"], nombre)
                _print_info(f"📊 Gráfica guardada en: {ruta}")

            # Actualizar historial con los mensajes de esta interacción
            historial = estado["messages"]

        except RuntimeError as e:
            _print_error(str(e))
        except Exception as e:
            logger.exception("Error en invoke")
            _print_error(f"Error inesperado: {e}")


if __name__ == "__main__":
    main()
