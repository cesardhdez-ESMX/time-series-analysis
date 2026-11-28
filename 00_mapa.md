# Caja de herramientas de previsión · Mapa

Guía rápida: **tengo este problema → uso esto**. Cada notebook explica cuándo usar cada método, trae una receta lista
para copiar, ejemplos con datos del curso comparados con la previsión base y una tabla de errores típicos.

Todas las funciones están en [`herramientas.py`](herramientas.py) (`from herramientas import *`).
Kernel: **Python (Time Series)**.

## ¿Prisa? Usa la plantilla

[`plantilla_prevision.ipynb`](plantilla_prevision.ipynb): pon tu CSV en la celda de configuración y ejecuta todo.

La plantilla:
1. Revisa la serie.
2. Compara con walk-forward las previsiones base, el suavizado exponencial, ARIMA, la regresión lineal y Random Forest. Prophet y las redes son opcionales.
3. Prueba también el promedio de los dos mejores.
4. Elige un método **solo si mejora claramente a la mejor previsión base**.
5. Devuelve la previsión final y, si se lo pides, la guarda en CSV.

Con champagne decide «mismo mes del año anterior» y con bolsa la ingenua, como se concluye en los notebooks.

## El flujo de trabajo (siempre igual)

1. **Preparar** la serie (01): fechas, huecos, duplicados, ¿transformar?
2. **Decidir cómo medir** (02): métrica y walk-forward. Nunca una sola partición, nunca R².
3. **Calcular las previsiones base** (03): es la vara de medir. Si un modelo no la mejora, no sirve.
4. **Probar modelos** (04-09), de más simple a más complejo, todos contra la base.
5. **Quedarte con el más simple** que mejore de forma clara y estable (en la mayoría de cortes).

## Tengo este problema → uso esto

| Situación | Empieza por | Notebook |
|---|---|---|
| Cualquier serie, antes de nada | Revisar y graficar; log si la oscilación crece con el nivel | [01](01_preparar_la_serie.ipynb) |
| No sé si mi modelo es bueno | Walk-forward + % de mejora frente a la mejor previsión base | [02](02_medir_bien.ipynb), [03](03_previsiones_base.ipynb) |
| Serie con ceros o valores cercanos a 0 | MAE/RMSE, **no** MAPE | [02](02_medir_bien.ipynb) |
| Mensual/trimestral con estacionalidad, pocos años | **Holt-Winters** y **SARIMA (+ log)**; probar su promedio | [04](04_suavizado_ets.ipynb), [05](05_arima.ipynb) |
| Estacionalidad que crece con el nivel | Holt-Winters multiplicativo, SARIMA sobre el log, Prophet multiplicativo | [04](04_suavizado_ets.ipynb), [05](05_arima.ipynb), [08](08_prophet.ipynb) |
| Estacionalidad muy marcada y estable (champagne) | Mismo periodo del año anterior; difícil de mejorar | [03](03_previsiones_base.ipynb) |
| Serie sin tendencia ni estacionalidad | Media o SES | [03](03_previsiones_base.ipynb), [04](04_suavizado_ets.ipynb) |
| Diaria de negocio (ventas, pedidos) con promociones, cierres o festivos | **Prophet + regresores** y poner a 0 los cierres conocidos | [08](08_prophet.ipynb) |
| Varias estacionalidades (semanal + anual) | Prophet, o ML con variables de calendario | [08](08_prophet.ipynb), [07](07_machine_learning.ipynb) |
| Tengo otra serie que quizá se adelanta a la mía | Granger para filtrar y **walk-forward para decidir**; regresor retardado ≥ horizonte | [06](06_varias_series.ipynb) |
| Necesito prever varias series que se influyen | VAR con pocos retardos, comparado con un modelo por serie | [06](06_varias_series.ipynb) |
| Quiero probar machine learning | Tabla de retardos + regresión lineal (log + diferenciar) antes que Random Forest | [07](07_machine_learning.ipynb) |
| Miles de series parecidas, alta frecuencia, clasificar señales | Redes neuronales (un modelo global) | [09](09_redes_neuronales.ipynb) |
| Precio de una acción / tipo de cambio | **Ingenua** (último valor). Ningún modelo la mejora de forma fiable | [03](03_previsiones_base.ipynb), [07](07_machine_learning.ipynb) |
| Riesgo financiero: cuánto se puede mover mañana, VaR | **GARCH(1,1) t** (o EWMA si no quieres ajustar) | [10](10_volatilidad_garch.ipynb) |

## Lo que salió con los datos del curso (walk-forward)

| Serie | Previsión base | Lo mejor | Mejora |
|---|---|---|---|
| **Pasajeros** (mensual, 6 cortes de 12 meses) | Estacional: RMSE 41,6 | SARIMA + log: **16,0**; regresión lineal log+diff: 17,7; Holt-Winters add/mul: 18,6; MLP: 20,9; Prophet mult.: 21,6 | ≈ −60 % de error |
| **Champagne** (mensual) | Mismo mes del año anterior | Ningún modelo la mejora de forma fiable | ≈ 0 % |
| **SPY** (bolsa, diaria) | Ingenua | Ninguno la mejora de forma fiable (Prophet mucho peor) | ≤ 0 % |
| **PIB EE. UU.** (trimestral, a 1 año) | Media histórica | AR(2) solo con el pasado del PIB; los VAR, peores que la media | +7 % |
| **Rossmann** (diaria, 6 semanas) | Semana anterior + cierres | Prophet + regresores (promociones) + cierres | ≈ −41 % de error |
| **Volatilidad SPY** (1 día, 2017-2018) | Volatilidad constante | GARCH(1,1) t: QLIKE 0,148 frente a 0,654; fallos del VaR mejor repartidos | — |

## Reglas de oro

1. **Sin previsión base no hay conclusión.** Un MAPE del 5 % puede ser malo si repetir el año anterior da un 4 %.
2. **Walk-forward, no una sola partición.** Con un solo corte, el ganador cambia por azar. En pasajeros, el MAPE de un mismo modelo fue del 3 % al 16 % según el corte.
3. **Lo simple suele ganar** en series cortas. Las redes no ganaron a la regresión lineal; Prophet no ganó a SARIMA en datos mensuales.
4. **Mide en la escala original.** Deshaz el log antes de calcular el error.
5. **Nada del futuro en el entrenamiento.** Escalado, tablas de retardos y la elección de épocas o hiperparámetros, solo con el pasado.
6. **Un regresor solo sirve si conoces su futuro.** Calendario, promociones, cierres, precio que fijas tú.
7. **Combinar dos buenos modelos** (promedio) suele ser más estable que elegir uno.

## Funciones de `herramientas.py`

| Para… | Funciones |
|---|---|
| Datos del curso | `cargar_dataset('pasajeros' / 'champagne' / 'spy')`, `cargar_macro()`, `cargar_rossmann(tienda)` |
| Revisar y dividir | `revisar_serie`, `dividir(serie, n_test)` |
| Medir | `metricas`, `tabla_metricas`, `mejora_vs(tabla, referencia)` |
| Previsiones base | `prevision_ingenua`, `prevision_estacional(train, h, periodo)`, `prevision_media`, `prevision_deriva` |
| Validar | `walk_forward(serie, prever, h, n_cortes)`, `comparar_walk_forward(serie, metodos, h, n_cortes)` |
| Modelos (devuelven `prever(train, h)`) | `prevedor_ets`, `prevedor_arima`, `prevedor_ml`, `prevedor_prophet`, `promedio(...)`, `con_boxcox(prever, lam)` |
| Machine learning y redes | `tabla_retardos`, `RedKeras('mlp' / 'cnn' / 'lstm')`, `preparar_tensorflow()` |
| Plantilla | `metodos_candidatos`, `evaluar_candidatos`, `indice_futuro` |
| Volatilidad | `rentabilidades`, `volatilidad_walk_forward`, `evaluar_volatilidad`, `cuantil_estandarizado` |
| Gráficos | `grafico_prevision(train, test, previsiones)` |

Un *prevedor* es cualquier función `prever(train, h)` que devuelve `h` valores. Así, cualquier método se evalúa igual:

```python
metodos = {'base': lambda t, h: prevision_estacional(t, h, periodo=12),
           'SARIMA + log': prevedor_arima(periodo=12, log=True),
           'Holt-Winters': prevedor_ets('add', 'mul', 12)}
mejora_vs(comparar_walk_forward(serie, metodos, h=12, n_cortes=6), referencia='base')
```
