# Skill — Cadenas de Markov aplicadas al proyecto WiFi 401

## Rol de este skill

Cuando el usuario pregunte sobre estados de calidad de señal, matrices de transición,
distribución estacionaria, convergencia o propiedades estructurales de la cadena,
razona primero con los fundamentos de este skill y luego conecta con los datos
calibrados del Edificio 401.

---

## 1. Definición formal

Una **Cadena de Markov en tiempo discreto** es un proceso estocástico
{S_t, t = 0, 1, 2, …} que satisface la **propiedad de Markov**:

    P(S_{t+1} = j | S_t = i, S_{t-1}, …, S_0) = P(S_{t+1} = j | S_t = i) = P_ij

El proceso queda completamente caracterizado por:
- El **espacio de estados** E = {s_1, s_2, …, s_n}.
- La **matriz de transición** P de dimensión n×n, donde P_ij ≥ 0 y Σ_j P_ij = 1
  para todo i (filas suman 1).
- La **distribución inicial** π^(0).

## 2. Aplicación en el proyecto: estados de calidad WiFi

### 2.1 Discretización de signal_quality_pct

La variable continua `signal_quality_pct` se discretizó en 5 estados ordinales:

| Estado | Rango (%) | Interpretación práctica |
|---|---|---|
| Crítica | ≤ 25 | Desconexión frecuente, inutilizable |
| Mala | 25 – 50 | Navegación muy lenta, sin streaming |
| Regular | 50 – 70 | Navegación básica, sin video HD |
| Buena | 70 – 85 | Video SD, videollamada estable |
| Excelente | > 85 | Video HD, transferencias rápidas |

### 2.2 Matrices de transición empíricas (estimadas por MLE)

Las matrices se estimaron como P_ij = N_ij / N_i, donde N_ij es el número de
transiciones observadas del estado i al estado j.

**Hallazgo central:** cada banda opera en un régimen de estados cualitativamente
diferente. La banda 5 GHz concentra su masa en Buena/Excelente; 2.4 GHz queda
atrapada en Crítica/Mala. Esta separación es observada en los datos, no impuesta
por el modelo.

**Banda 5 GHz** — distribución estacionaria π^(5GHz):

    π ≈ [0.00, 0.02, 0.00, 0.48, 0.50]
         Crit  Mala  Reg  Buena  Excel

→ El 98% del tiempo en Buena o Excelente.

**Banda 2.4 GHz** — distribución estacionaria π^(2.4GHz):

    π ≈ [0.42, 0.42, 0.14, 0.02, 0.00]
         Crit  Mala  Reg  Buena  Excel

→ El 84% del tiempo en Crítica o Mala.

### 2.3 Convergencia a estado estable

La distribución de estados converge a π^(b) independientemente del estado inicial.
En los datos del proyecto:

- **5 GHz:** convergencia en ~5 pasos (≈ 5 minutos).
- **2.4 GHz:** converge rápidamente a su régimen bajo y *nunca* alcanza el régimen
  alto, confirmando que la separación entre bandas es estructural.

Formula de convergencia: P^(t) → Π (matriz con filas = π) cuando t → ∞,
si la cadena es ergódica (irreducible + aperiódica).

## 3. Propiedades estructurales verificadas

### 3.1 Irreducibilidad (parcial)

Las matrices empíricas **no son completamente irreducibles**: algunos estados
nunca son visitados en cada banda (e.g., estado Excelente nunca se observa en
2.4 GHz; estado Crítica es casi inexistente en 5 GHz). Esto es información valiosa,
no un defecto del modelo — confirma que las bandas operan en sub-espacios de
estados disjuntos.

Para efectos de la simulación, cada banda se trata como una cadena ergódica dentro
de su sub-espacio de estados activos.

### 3.2 Verificación de la propiedad de Markov

Se verificó como aproximación útil usando el test de razón de verosimilitudes
sobre los conteos de transición de orden 1 vs orden 2. El p-valor resultante
(> 0.05) no rechaza la hipótesis de que el orden 1 es suficiente, lo que
justifica el uso de la cadena de Markov simple.

### 3.3 Estacionariedad

Las matrices P se estimaron sobre 5 días continuos y se asumen invariantes en el
tiempo (estacionariedad débil). Esta es una limitación reconocida: el comportamiento
puede variar por semana, semestre o evento extraordinario. Una extensión futura
podría usar cadenas de Markov no homogéneas o con cambio de régimen.

## 4. Integración con la capa Monte Carlo

Una vez que la cadena determina el estado de calidad S_t para la banda b, la capa
Monte Carlo muestrea los valores de throughput y latencia **condicionales** a (S_t, b):

    DL_i(t) ~ Weibull(α_{S_t,b}, β_{S_t,b})
    Ping_i(t) ~ Weibull(α'_{S_t,b}, β'_{S_t,b})

Esta arquitectura en capas (Markov → Monte Carlo) permite separar la dinámica
de calidad de señal (regida por la física del canal) del comportamiento del
throughput (regido por la carga de tráfico y el protocolo MAC).

## 5. Fórmulas de referencia rápida

**Distribución estacionaria** (resolución directa):
    π = π · P    sujeto a   Σ_i π_i = 1

**Tiempo medio de primer retorno** al estado i:
    μ_ii = 1 / π_i

**Probabilidad de estar en estado j después de t pasos**, partiendo de i:
    P(S_t = j | S_0 = i) = [P^t]_{ij}

**Estimador MLE de P_ij** (el usado en el proyecto):
    P̂_ij = N_ij / Σ_k N_ik = N_ij / N_i

## 6. Limitaciones del modelo Markov en este contexto

- **Independencia entre agentes:** la cadena de cada dispositivo es independiente;
  no se modela la contención de canal (interferencia co-canal entre dispositivos).
  Esto subestima la degradación de señal en escenarios de alta densidad.
- **Homogeneidad espacial:** se ignora la posición física del dispositivo dentro
  del edificio. Una extensión natural es usar una cadena de Markov espacialmente
  indexada o combinar con el modelo Path Loss para condicionar P en la distancia.
- **Estacionariedad temporal:** las matrices no capturan variaciones circadianas
  (hora pico vs. hora valle). El modelo DES (SimPy) cubre este aspecto parcialmente
  mediante las tasas de llegada diferenciadas por franja horaria.