# Contexto para Claude

Caja de herramientas práctica, **en español y sin fórmulas**, para prever series temporales: de las previsiones base a
las redes neuronales. El objetivo es decidir bien y no engañarse con los resultados. El autor la usa para trabajar
haciendo previsiones; la revisa notebook a notebook y pide cambios para que se entienda mejor.

## Qué hay

- `herramientas.py`: todas las funciones (`from herramientas import *`). La tabla de funciones está en `00_mapa.md`.
- `00_mapa.md`: «tengo este problema → uso esto», resultados por serie y reglas de oro.
- `01`–`10`: un notebook por técnica (preparar, medir, previsiones base, ETS, ARIMA, varias series, ML, Prophet,
  redes, GARCH). Cada uno: cuándo usarla, receta, ejemplos (pasajeros, champagne, SPY y otros), errores típicos.
- `plantilla_prevision.ipynb`: CSV en la celda CONFIG → revisa la serie, compara todos los métodos con walk-forward y
  elige uno solo si mejora claramente a la mejor previsión base (≥ 5 % y gana en ≥ la mitad de los cortes).
- `datos/`: se descarga sola la primera vez (curl, o wget si no hay curl). No se sube.

## Convenciones (respetarlas en cualquier cambio)

- Todo método es un *prevedor* `prever(train, h)` que devuelve `h` valores, y se evalúa con `walk_forward` /
  `comparar_walk_forward` frente a la mejor previsión base (`mejora_vs(tabla, referencia)`).
- Nunca una sola partición; las métricas, en la escala original (deshacer log/Box-Cox antes de medir).
- Log: sí para ARIMA, regresión, ML y redes; no para Holt-Winters y Prophet (usar su modo multiplicativo). Nunca
  las dos cosas a la vez.
- Textos: sencillos, frases cortas, tablas que se lean solas. Si el autor pide «más sencillo», recortar de verdad.
- Cada sección de resultados lleva su gráfico (`grafico_prevision`).
- **Toda cifra que se cite en el texto debe comprobarse en las salidas reales** del notebook tras ejecutarlo. Es
  preferible no dar un dato que dar uno poco fiable.
- En las tablas de Holt-Winters, «HW add / mul» = tendencia `add`, estacionalidad `mul`.

## Cómo trabajar

- Editar notebooks con scripts de Python (nbformat), haciendo antes una copia de seguridad, y ejecutarlos con
  nbconvert/nbclient. Un solo notebook a la vez y con 1 hilo (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`,
  `MKL_NUM_THREADS=1`): el portátil se queda sin memoria con facilidad.
- Kernel: **Python (Time Series)** (el `.venv` del proyecto con `requirements.txt`, Python 3.12).
- Tras abrir en VS Code un notebook editado fuera, cerrar la pestaña sin guardar y reabrirla (Revert no basta).
- Después de cada cambio terminado: commit y push a `origin/main`.

## Reglas del repositorio (público, MIT)

- **No subir nunca material del curso** (*Time Series Analysis, Forecasting, and Machine Learning in Python*, Lazy
  Programmer): ni sus notebooks, ni versiones comentadas, ni transcripciones, ni los datos. Solo trabajo propio.
- Commits con el email noreply de GitHub del autor (`236878927+cesardhdez-ESMX@users.noreply.github.com`), nunca
  su email personal.

## Estado de la revisión con el autor (diciembre de 2026)

- Revisados y cerrados: 01, 02, 03.
- 04: en curso (tabla de Holt-Winters ya reescrita con columnas *Tendencia* / *Estacionalidad*).
- Pendientes: 05, 06 (nunca revisado a fondo), 07, 08, 09, 10, plantilla.
- Actualizar esta lista al cerrar cada notebook.
