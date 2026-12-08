# Time Series Analysis · Caja de herramientas de previsión

Guía práctica en español para prever series temporales, de lo más simple a las redes neuronales. Cada técnica viene
con:

- cuándo usarla,
- una receta lista para copiar,
- ejemplos con datos reales **comparados con una previsión base mediante validación walk-forward**,
- una tabla de errores típicos.

Sin fórmulas: el objetivo es decidir bien y no engañarse con los resultados.

## Por dónde empezar

- **[`00_mapa.md`](00_mapa.md)**: «tengo este problema → uso esto», con lo que salió en cada ejemplo.
- **[`plantilla_prevision.ipynb`](plantilla_prevision.ipynb)**: pon tu CSV en la celda de configuración y ejecuta todo.
  1. Revisa la serie.
  2. Compara con walk-forward todos los métodos.
  3. Elige uno **solo si mejora claramente a la mejor previsión base**.
  4. Devuelve la previsión.

## Contenido

| Notebook | Qué enseña |
|---|---|
| [01 · Preparar la serie](01_preparar_la_serie.ipynb) | Fechas, huecos, transformaciones (log, Box-Cox) y cómo elegirlas |
| [02 · Medir bien](02_medir_bien.ipynb) | Métricas y sus trampas (R², MAPE), walk-forward |
| [03 · Previsiones base](03_previsiones_base.ipynb) | Ingenua, estacional, media y deriva: la vara de medir |
| [04 · Suavizado exponencial](04_suavizado_ets.ipynb) | SES, Holt, Holt-Winters e intervalos de predicción |
| [05 · ARIMA / SARIMA](05_arima.ipynb) | Estacionariedad, `auto_arima`, diagnóstico de residuos |
| [06 · Varias series](06_varias_series.ipynb) | Granger y VAR: significativo no es lo mismo que útil para prever |
| [07 · Machine learning](07_machine_learning.ipynb) | Tablas de retardos, por qué los árboles no extrapolan, fugas de datos |
| [08 · Prophet](08_prophet.ipynb) | Regresores conocidos (promociones, cierres) y estacionalidades múltiples |
| [09 · Redes neuronales](09_redes_neuronales.ipynb) | MLP, CNN y LSTM frente a una regresión lineal; inestabilidad por semilla |
| [10 · Volatilidad (GARCH)](10_volatilidad_garch.ipynb) | Prever el riesgo, no el valor: GARCH, EWMA y VaR |

Todas las funciones están en [`herramientas.py`](herramientas.py). Todos los métodos se usan igual (`prever(train, h)`),
así que cualquiera se evalúa con el mismo walk-forward:

```python
from herramientas import *

serie = cargar_dataset('pasajeros')
metodos = {'base': lambda t, h: prevision_estacional(t, h, periodo=12),
           'SARIMA + log': prevedor_arima(periodo=12, log=True),
           'Holt-Winters': prevedor_ets('add', 'mul', 12)}
mejora_vs(comparar_walk_forward(serie, metodos, h=12, n_cortes=6), referencia='base')
```

## Algunas conclusiones

- **Sin una previsión base no hay conclusión.** En champagne, ningún modelo mejoró de forma fiable a «el mismo mes del año
  anterior»; en bolsa, ninguno a «el último precio».
- **Lo simple suele ganar en series cortas.** En pasajeros, SARIMA y una regresión lineal superaron a todas las redes
  neuronales.
- **Un solo corte engaña.** El mismo método tuvo un error del 3 % o del 16 % según el año evaluado.
- **Los regresores conocidos de antemano son lo que más aporta en datos de negocio.** En ventas diarias, Prophet con
  promociones y cierres redujo el error un 40 %.

## Instalación

Requisitos: Python 3.12 (Windows, Linux o Mac). Los datos se descargan solos la primera vez.

Linux / Mac:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name time_series_analysis --display-name "Python (Time Series)"
```

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m ipykernel install --user --name time_series_analysis --display-name "Python (Time Series)"
```

Abre los notebooks con el kernel **Python (Time Series)**.

## Origen y datos

La selección de temas y los conjuntos de datos parten del curso *Time Series Analysis, Forecasting, and Machine Learning
in Python* (Lazy Programmer). Los notebooks, el código y las conclusiones de este repositorio son trabajo propio: cada
método se ha vuelto a evaluar con walk-forward frente a previsiones base, y se corrigieron errores encontrados en el
material original.

Este repositorio no incluye material del curso ni los datos, que se descargan de la web pública del curso al ejecutar.

## Licencia

[MIT](LICENSE).
