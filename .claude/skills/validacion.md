# Skill — Validación del modelo: criterios, datos piloto y procedimiento

## Rol de este skill

Cuando el usuario pregunte sobre si el modelo es correcto, cómo se valida,
qué significan RMSE y MAPE, o cómo comparar resultados simulados con datos reales,
razona con este skill. Úsalo también cuando el agente Validador evalúe la calidad
de una corrida.

---

## 1. Filosofía de validación en simulación estocástica

Un modelo de simulación es válido si **reproduce el comportamiento relevante del
sistema real** con suficiente precisión para el propósito de la toma de decisiones.

La validación no busca demostrar que el modelo es idéntico a la realidad — eso es
imposible. Busca demostrar que las diferencias entre modelo y realidad son
suficientemente pequeñas como para confiar en las conclusiones del modelo.

Estrategias de validación usadas en el proyecto:

| Estrategia | Implementación |
|---|---|
| Validación de momentos | Comparar media y desviación estándar simulada vs. empírica |
| Validación visual | Histograma empírico vs. histograma simulado (Figura 6) |
| Validación con datos holdout | Modelo calibrado en 5 000 obs.; validado en 135 obs. piloto |
| Validación por tercero | Revisión externa del acta de verificación |

## 2. Datos de referencia — mediciones piloto (Avance 2)

Las 135 mediciones piloto se recolectaron entre el 17 y 21 de marzo de 2026,
antes del dataset principal. Son **independientes** del conjunto de calibración,
lo que las hace adecuadas como conjunto de validación.

```python
MEDICIONES_PILOTO = {
    'descarga_baja_mbps':   {'mean': 21.7, 'std': 3.2,  'n': 45},
    'descarga_alta_mbps':   {'mean':  8.3, 'std': 5.1,  'n': 45},
    'latencia_alta_ms':     {'mean': 142,  'std': 58,   'n': 45},
    'rssi_todas_dbm':       {'mean': -72,  'std': 9.4,  'n': 135},
}
```

**Interpretación de los nombres:**
- `descarga_baja_mbps` → throughput en franja horaria Baja (07:00–08:00), todas bandas.
- `descarga_alta_mbps` → throughput en franja horaria Alta (11:00–13:00), todas bandas.
- `latencia_alta_ms`   → latencia (ping) en franja Alta.
- `rssi_todas_dbm`     → RSSI promedio de todas las mediciones, todas bandas y franjas.

## 3. Métricas de validación: RMSE y MAPE

### 3.1 RMSE — Root Mean Square Error

    RMSE = √( (1/n) · Σ (observado_i − predicho_i)² )

- Mismas unidades que la variable (dB para RSSI, % para bloqueo).
- Sensible a errores grandes (penaliza outliers).
- Útil para comparar con la variabilidad natural del sistema.

### 3.2 MAPE — Mean Absolute Percentage Error

    MAPE = (100/n) · Σ |observado_i − predicho_i| / |observado_i|

- Adimensional (en %).
- Interpretable sin contexto: "el modelo se equivoca en promedio X%".
- **Criterio de aceptación del proyecto: MAPE ≤ 20%.**

### 3.3 Aplicación en el proyecto

**Validación del modelo Path Loss (RSSI):**

El modelo predice la distribución de RSSI para 2.4 GHz a d = 8 m (distancia
media del edificio). Se compara la media y desviación estándar predichas con
el piloto (`rssi_todas_dbm`):

    RMSE_RSSI = √( (media_modelo − media_piloto)² + (std_modelo − std_piloto)² )
    MAPE_RSSI = |media_modelo − media_piloto| / |media_piloto| × 100

Resultado observado: **MAPE_RSSI < 5%** → validación exitosa.

**Validación del modelo DES (congestión):**

Se compara `pct_bloqueo` del DES en franja Alta con la pérdida de paquetes
observada en el piloto (6.8%):

    RMSE_perdida = |pct_bloqueo_modelo − 6.8%|
    MAPE_perdida = |pct_bloqueo_modelo − 6.8%| / 6.8% × 100

Resultado observado: **MAPE_perdida < 15%** → validación exitosa (criterio ≤ 20%).

## 4. Tabla de validación de momentos (Avance 3)

Esta tabla resume la validación cruzada entre datos empíricos principales y
resultados simulados (18 900 observaciones equivalentes):

| Variable | Empírico | Simulado | Diferencia |
|---|---|---|---|
| Download 5 GHz (Mbps) | 30.11 | 30.09 | 0.07% |
| Download 2.4 GHz (Mbps) | 5.22 | 5.23 | 0.19% |
| % tiempo banda 2.4 GHz | 30.2% | 30.0% | 0.66 pp |
| % estado Excelente | 50.86% | 50.81% | 0.05 pp |
| % estado Mala | 23.66% | 23.61% | 0.05 pp |

Todas las diferencias son menores al 1%, lo que indica un ajuste excelente del
modelo a los datos de entrenamiento.

## 5. Procedimiento de validación para el agente

Cuando el agente Validador evalúe una corrida, debe seguir este procedimiento:

### Paso 1 — Identificar qué modelo se ejecutó
- ¿Se corrió `run_path_loss`? → validar contra `rssi_todas_dbm`.
- ¿Se corrió `run_des`? → validar contra `descarga_baja_mbps`, `descarga_alta_mbps`
  o `latencia_alta_ms` según la franja.

### Paso 2 — Calcular RMSE y MAPE

```python
rmse = sqrt((observado - predicho)**2)          # para comparación de medias
mape = abs(observado - predicho) / abs(observado) * 100
```

### Paso 3 — Emitir veredicto

```
✓ VALIDACIÓN EXITOSA   si MAPE ≤ 20%
✗ VALIDACIÓN FALLIDA   si MAPE > 20%  → sugerir revisión de parámetros
```

### Paso 4 — Redactar la conclusión de validación

El veredicto debe incluir:
- El valor numérico de MAPE y RMSE.
- El dato de referencia (piloto) usado.
- Una interpretación en lenguaje natural del significado del error.
- Si falla: una hipótesis sobre la causa (e.g., parámetro fuera de rango calibrado).

## 6. Interpretación de errores de validación

| MAPE | Interpretación | Acción sugerida |
|---|---|---|
| < 5% | Excelente — modelo muy fiel a los datos | Ninguna |
| 5% – 10% | Bueno — error práctico despreciable | Documentar y continuar |
| 10% – 20% | Aceptable — dentro del criterio del proyecto | Documentar la fuente de error |
| 20% – 35% | Marginal — revisar parámetros | Recalibrar o revisar supuestos |
| > 35% | Inaceptable — el modelo no representa el sistema | Revisar arquitectura del modelo |

## 7. Validación de escenarios what-if

Para los escenarios what-if no existe un "dato real" contra el cual comparar
(las intervenciones aún no se han implementado en el Edificio 401). En este caso,
la validación se hace por **coherencia interna**:

1. El escenario INTEGRAL debe producir mejores métricas que cualquier escenario
   individual (superaditividad razonable).
2. El escenario Base actual debe reproducir los datos del piloto dentro del MAPE ≤ 20%.
3. Los cambios en los parámetros deben producir cambios en la dirección esperada
   (e.g., aumentar K debe reducir pct_bloqueo; reducir p_col debe reducir T_cola).

Si alguna de estas condiciones se viola, hay un error en la implementación de las tools.

## 8. Limitaciones de la estrategia de validación

- El conjunto piloto (n=135) es pequeño. Los intervalos de confianza de las medias
  piloto son amplios, lo que permite que modelos con errores moderados pasen el MAPE ≤ 20%.
- La validación es de momentos (media, desviación), no de distribución completa.
  Un modelo podría tener la media correcta pero la distribución incorrecta.
- Los datos piloto son de marzo 2026; el dataset principal es de mayo 2026. Si el
  comportamiento del sistema varió entre esas fechas (cambios de configuración, más
  dispositivos), la comparación piloto–principal puede estar sesgada.