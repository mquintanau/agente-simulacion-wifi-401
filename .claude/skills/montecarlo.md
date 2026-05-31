# Skill — Simulación de Monte Carlo: distribuciones y throughput WiFi 401

## Rol de este skill

Cuando el usuario pregunte sobre ajuste de distribuciones, selección de la
distribución de throughput o latencia, criterios AIC/BIC, prueba KS, generación
de números aleatorios o la capa Monte Carlo del modelo, razona con este skill y
conecta con los resultados calibrados del proyecto.

---

## 1. Principio de Monte Carlo en el contexto WiFi

La **capa Monte Carlo** del modelo resuelve el siguiente problema:

> Dado que el dispositivo i está en el estado de calidad S_t y conectado a la
> banda b, ¿cuál es su throughput de descarga DL_i(t) y su latencia Ping_i(t)?

En lugar de usar el valor medio, se muestrea una realización de la distribución
de probabilidad ajustada a los datos empíricos. Esto captura la variabilidad
real observada en las 5 000 mediciones del Edificio 401.

El proceso sigue el esquema estándar:
1. Ajustar distribuciones candidatas a los datos observados.
2. Seleccionar la mejor distribución por criterio AIC.
3. En cada paso de simulación, generar una muestra aleatoria de esa distribución.
4. Usar la muestra como valor del indicador para ese agente en ese instante.

## 2. Distribuciones candidatas evaluadas

Para cada variable continua del modelo se compararon:

| Distribución | Parámetros | Por qué candidata |
|---|---|---|
| Normal | μ, σ | Referencia simétrica; aplica a RSSI por modelo gaussiano del canal |
| Lognormal | σ, loc, scale | Asimetría positiva; común en tiempos de servicio |
| Gamma | a, loc, scale | Soporte positivo, forma flexible |
| Weibull | c, loc, scale | Cola pesada, soporte positivo; común en redes inalámbricas |

El criterio de selección es el **AIC** (Akaike Information Criterion):

    AIC = 2k − 2·log(L̂)

donde k = número de parámetros de la distribución y L̂ = verosimilitud maximizada.
Menor AIC → mejor balance entre ajuste y parsimonia.

## 3. Resultados del ajuste (calibración sobre 5 000 mediciones)

### 3.1 Throughput de descarga (download_mbps)

**Banda 5 GHz:** distribución óptima → **Weibull**
- Justificación: la distribución empírica muestra asimetría positiva con cola
  derecha pronunciada (ráfagas de alta velocidad puntuales) y soporte estrictamente
  positivo. La Weibull captura ambas características con solo 2 parámetros de forma.

**Banda 2.4 GHz:** distribución óptima → **Weibull**
- El throughput en 2.4 GHz tiene mayor asimetría y la masa se concentra en valores
  bajos (3–8 Mbps), lo que la Weibull representa mejor que la Normal.

### 3.2 Throughput de subida (upload_mbps)

Mismo comportamiento que descarga, distribución Weibull en ambas bandas.

### 3.3 Latencia (ping_ms)

Distribución óptima → **Weibull** en ambas bandas.
- La latencia tiene cola derecha muy pesada: picos esporádicos de 200–500 ms
  en franja Alta con 2.4 GHz. La Weibull captura este comportamiento mejor que
  la Gamma o la Lognormal.

### 3.4 RSSI (rssi_dbm)

Distribución óptima → **Normal**
- Coherente con el modelo teórico: el shadowing log-normal produce una distribución
  Normal del RSSI en escala dBm. El modelo Path Loss lo asume explícitamente con
  el término X_sigma ~ N(0, σ²).

### 3.5 Tiempo de servicio DES (t_servicio_min)

Derivado como: t_serv = (25 MB × 8 bits/byte) / download_mbps / 60

Distribución óptima → **Lognormal**
- Transformación no lineal de la Weibull de download produce una distribución
  aproximadamente lognormal, lo cual es consistente con la literatura de tiempos
  de servicio en sistemas de colas (Law, 2014).

Parámetros calibrados: `(shape, loc, scale)` obtenidos con `scipy.stats.lognorm.fit()`
sobre la serie `df['t_servicio_min']`.

## 4. Prueba de bondad de ajuste — Kolmogorov-Smirnov

La prueba KS mide la máxima diferencia entre la CDF empírica F_n(x) y la CDF
teórica F(x):

    D_n = sup_x |F_n(x) − F(x)|

Se rechaza H₀ (los datos siguen la distribución) si D_n > valor crítico α.

### Interpretación para muestras grandes (n > 1 000)

Con n = 5 000, la prueba KS es **hipersensible**: detecta desviaciones triviales
que no tienen relevancia práctica. En el proyecto, los estadísticos D están en el
rango 0.05–0.07, lo que indica:

- H₀ es rechazada formalmente (p < 0.05).
- Pero el ajuste es **razonablemente bueno a efectos de simulación**: la estructura
  modal, la media, la varianza y la cola de la distribución empírica se reproducen
  correctamente por la distribución teórica ajustada.

**Conclusión operacional:** se acepta la distribución Weibull como aproximación
útil para la simulación, documentando que el rechazo KS se debe al tamaño muestral
y no a un mal ajuste estructural. Esta decisión está respaldada por el criterio AIC
(el menor entre los candidatos) y por la validación visual de los histogramas
(Figura 2 del informe).

## 5. Convergencia y error estándar de Monte Carlo

El error estándar de una estimación Monte Carlo de la media disminuye como:

    SE = σ / √R

donde R es el número de réplicas independientes. En el proyecto se usan R = 20
réplicas (sección 6.7 del código), lo que da:

- Para T_sistema_medio ≈ 0.20 min, σ ≈ 0.04 min → SE ≈ 0.009 min.
- IC 95%: media ± 1.96 × SE (calculado con t-Student para muestras pequeñas).

El warm-up de los primeros 30 pasos (30 minutos) se descarta para eliminar el
sesgo de las condiciones iniciales arbitrarias.

## 6. Generación de números aleatorios

El simulador usa `numpy.random.default_rng(seed)` para cada réplica, pasando una
semilla diferente por corrida. Esto garantiza:
- **Reproducibilidad:** la corrida con semilla 42 produce siempre el mismo resultado.
- **Independencia entre réplicas:** semillas distintas generan secuencias ortogonales.

El generador subyacente es el **PCG64** (Permuted Congruential Generator), que pasa
las pruebas estándar de aleatoriedad (TestU01 BigCrush).

## 7. Fórmulas de referencia rápida

**AIC:**  `AIC = 2k − 2·log(L̂)`  (menor es mejor)

**BIC:**  `BIC = k·log(n) − 2·log(L̂)`  (penaliza más el número de parámetros)

**Estadístico KS:**  `D_n = sup_x |F_n(x) − F(x)|`

**PDF Weibull:**  `f(x; c) = c·x^(c−1)·exp(−x^c)`  para x > 0

**PDF Lognormal:**  `f(x; σ) = (1/(x·σ·√(2π)))·exp(−(ln x)²/(2σ²))`

**Error estándar Monte Carlo:**  `SE = σ̂ / √R`

## 8. Limitaciones de la capa Monte Carlo

- Las distribuciones se ajustan sobre el total de mediciones por banda, sin
  condicionar en el estado de calidad. Una extensión más precisa sería ajustar
  distribuciones separadas por (estado, banda), lo que requeriría más datos por celda.
- La independencia entre muestras sucesivas asume que el throughput en t+1 no
  depende del throughput en t (más allá del estado markoviano). Esta suposición
  puede ser violada en ráfagas de tráfico sostenidas.