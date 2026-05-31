# Skill — Simulación de Eventos Discretos (DES) con SimPy: WiFi 401

## Rol de este skill

Cuando el usuario pregunte sobre congestión, colas, franja horaria, CSMA/CA,
capacidad del AP, bloqueos, tiempo de espera o escenarios what-if de infraestructura,
razona con este skill y conecta con los parámetros calibrados del proyecto.

---

## 1. Fundamento: Simulación de Eventos Discretos

En una **Simulación de Eventos Discretos (DES)** el estado del sistema cambia solo
en instantes discretos (eventos). Entre eventos, el sistema permanece constante.

Los componentes del modelo DES del proyecto son:

| Componente | Instancia en el proyecto |
|---|---|
| **Entidad** | Dispositivo (estudiante/docente) que intenta transmitir |
| **Recurso** | Punto de Acceso (AP) con capacidad K sesiones simultáneas |
| **Cola** | FIFO con cola máxima de 30 entidades (bloqueo si se supera) |
| **Eventos** | Llegada, inicio de servicio, fin de servicio |
| **Reloj** | Next-event time advance (SimPy `env.now`) |
| **Proceso de llegada** | Poisson con tasa λ (llegadas/min) por franja horaria |
| **Proceso de servicio** | Tiempo de sesión ~ Lognormal(σ, loc, scale) |

El modelo implementa un sistema **M/G/K/30** (Poisson arrivals, General service,
K servers, cola finita de 30).

## 2. Protocolo CSMA/CA — back-off exponencial binario (802.11)

El estándar WiFi (IEEE 802.11) usa **CSMA/CA** (Carrier Sense Multiple Access with
Collision Avoidance). Cuando dos dispositivos transmiten simultáneamente hay colisión
y ambos deben esperar un tiempo aleatorio (back-off) antes de reintentar.

### Implementación en el simulador

```python
carga = ap.count / ap.capacity          # fracción de ocupación del AP
p_col = min(0.75, p_col_base × (1 + 5 × carga))   # prob. colisión crece con carga

n_reintentos = 0
while random() < p_col and n_reintentos < 8:
    ventana = (2^n_reintentos) × backoff_medio      # back-off exponencial binario
    yield env.timeout(Exponential(ventana))
    p_col *= 0.6        # prob. decrece con cada reintento exitoso
    n_reintentos += 1
```

**Parámetro calibrado:** `p_col_base = 0.03` — obtenido por grid search minimizando
`|pct_bloqueo_modelo − 6.8%|` (pérdida de paquetes observada en el piloto, franja Alta).

**Back-off medio base:** `0.05 min (3 segundos)` — tiempo típico de back-off en 802.11n.

## 3. Parámetros calibrados por franja horaria

Las tasas de llegada se estiman a partir de la densidad de marcas temporales en
el dataset, segmentadas por franja:

| Franja | Horas | λ (llegadas/min) | Ocupación típica |
|---|---|---|---|
| Alta | 11:00–13:00 | 30 | ~95% del AP |
| Media | 15:00–17:00 | 18 | ~65% del AP |
| Baja | 07:00–08:00 | 8 | ~30% del AP |

**Capacidad efectiva del AP:** K = 15 sesiones simultáneas.
(Nota: la capacidad nominal del AP puede ser mayor, pero la interferencia co-canal
entre dispositivos en el mismo canal reduce la capacidad efectiva observada.)

## 4. Métricas de salida del DES

| Métrica | Símbolo | Descripción |
|---|---|---|
| `atendidos` | — | Total de dispositivos que completaron su sesión |
| `bloqueos` | — | Dispositivos rechazados por cola llena (> 30) |
| `pct_bloqueo` | Pb | bloqueos / (bloqueos + atendidos) |
| `tiempo_sistema_medio` | W | Tiempo promedio total (espera + servicio), en min |
| `tiempo_cola_medio` | Wq | Tiempo promedio de espera en cola, en min |
| `long_cola_media` | Lq | Número medio de entidades en cola + en servicio |
| `long_cola_max` | — | Máximo histórico de la cola en la simulación |

### Relaciones de Little

El modelo satisface (en estado estable):

    L = λ × W          (número medio en el sistema)
    Lq = λ × Wq        (número medio en cola)
    W = Wq + E[S]      (tiempo sistema = espera + servicio)

Estas relaciones son útiles para verificar la consistencia interna de los resultados.

## 5. Escenarios what-if implementados

Los 5 escenarios comparan intervenciones sobre la infraestructura del edificio:

| Escenario | gabinete_db | p_col_base | K efectivo | Descripción |
|---|---|---|---|---|
| Base actual | 0 | 0.03 | 15 | Situación sin intervención |
| (a) Solo liberar | −14 | 0.03 | 15 | Liberar APs de gabinetes metálicos → −14 dB atenuación |
| (b) Solo canales | 0 | 0.01 | 15 | Replanificar canales → menos colisiones |
| (c) Solo capac. | 0 | 0.03 | 25 | APs adicionales / ajuste potencia |
| INTEGRAL (a+b+c) | −14 | 0.01 | 25 | Combinación de las tres intervenciones |

**Interpretación de gabinete_db:** el parámetro `atenuacion_adicional_db` del
`PathLossModel` absorbe el efecto de los gabinetes metálicos. Liberarlos equivale
a eliminar ≈ 14 dB de pérdida adicional, lo que mejora directamente el RSSI y la
probabilidad de cobertura.

**Cómo leer los resultados:**
- `%_Bloqueo` → fracción de dispositivos que no logran conectarse (menor es mejor).
- `%_Cobertura` → fracción de puntos en la grilla (1–30 m) con RSSI ≥ −67 dBm
  (mayor es mejor; −67 dBm es el umbral de calidad "Buena" según el estándar 802.11).
- `T_cola_min` → tiempo medio de espera antes de poder transmitir (menor es mejor).

## 6. Análisis de sensibilidad

El simulador barre λ ∈ {10, 20, 30, 40, 50, 60, 75} llegadas/min con K y p_col_base
fijos (base actual). Los resultados esperados:

- Para λ < K × μ (carga < 1): el sistema es estable, Lq es pequeña.
- Para λ ≈ K × μ: el sistema se aproxima a la saturación, Wq crece rápidamente.
- Para λ > K × μ: el sistema está sobrecargado, Pb sube significativamente.

El punto de saturación del sistema base (K=15, p_col=0.03) se observa
empíricamente alrededor de λ ≈ 40–45 llegadas/min.

## 7. Warm-up y réplicas

**Warm-up:** los primeros 30 minutos de simulación se descartan. El sistema parte
de una cola vacía (condición inicial irreal) y necesita tiempo para alcanzar el
régimen estacionario. El warm-up se identifica visualmente en la Figura 5 del
informe como el intervalo donde el throughput aún no se ha estabilizado.

**Réplicas:** se corren R = 20 réplicas independientes con semillas distintas
(SEED+0, SEED+1, …, SEED+19). El IC 95% se calcula con t-Student:

    IC 95% = x̄ ± t_{0.025, R-1} × (s / √R)

Con R = 20, el IC es conservador pero aceptable para el nivel de precisión requerido.

## 8. Limitaciones del modelo DES en este contexto

- **Independencia entre dispositivos:** el modelo asume que cada dispositivo genera
  tráfico independientemente, sin modelar sincronización de tráfico (e.g., todos
  los estudiantes acceden al mismo recurso simultáneamente al inicio de clase).
- **Canal único:** se modela un solo AP. La red real del Edificio 401 tiene múltiples
  APs con handoff entre ellos, lo que el modelo no captura.
- **Tráfico sintético:** la distribución Lognormal de tiempos de servicio aproxima
  el comportamiento real, pero no distingue entre tipos de tráfico (streaming,
  navegación, transferencia de archivos), que tienen patrones muy diferentes.
- **Extensión sugerida:** incorporar un modelo de Eventos Discretos con múltiples
  APs y handoff, o usar Ecuaciones Diferenciales Estocásticas para el RSSI continuo
  (Ornstein-Uhlenbeck), como se menciona en §7 del informe.