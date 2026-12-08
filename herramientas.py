"""Caja de herramientas para previsión de series temporales.

Funciones reutilizables que usan todos los notebooks de esta carpeta y la plantilla.
Uso:  from herramientas import *
"""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATOS = Path(__file__).parent / 'datos'


def _descargar(url: str, fichero: Path) -> None:
    """Descarga url en fichero con curl (viene de serie en Windows 10/11, Mac y casi todo Linux) o, si no está, wget.

    Escribe primero en un fichero temporal: si la descarga se corta, no queda un fichero a medias.
    """
    temporal = fichero.with_name(fichero.name + '.parcial')
    if shutil.which('curl'):
        orden = ['curl', '-sSfL', '-o', str(temporal), url]
    elif shutil.which('wget'):
        orden = ['wget', '-q', '-O', str(temporal), url]
    else:
        raise RuntimeError(f'Instala curl o wget, o descarga a mano {url} en {fichero}')
    subprocess.run(orden, check=True)
    temporal.replace(fichero)

# ---------------------------------------------------------------------------
# Datasets del curso
# ---------------------------------------------------------------------------
_URL = 'https://lazyprogrammer.me/course_files/'
DATASETS = {
    # nombre: (url, columna de fecha, columna de valor, frecuencia, descripción)
    'pasajeros': (_URL + 'airline_passengers.csv', 'Month', 'Passengers', 'MS',
                  'Pasajeros aéreos mensuales (miles), 1949-1960. Tendencia + estacionalidad creciente.'),
    'champagne': (_URL + 'timeseries/perrin-freres-monthly-champagne.csv', 'Month', None, 'MS',
                  'Ventas mensuales de champán, 1964-1972. Estacionalidad muy marcada (pico en diciembre).'),
    'spy': (_URL + 'SPY.csv', 'Date', 'Close', None,
            'Cierre diario del ETF SPY (S&P 500), 2010-2018. Precio bursátil: casi un paseo aleatorio.'),
}


def cargar_dataset(nombre: str) -> pd.Series:
    """Descarga (solo la primera vez) y devuelve un dataset del curso como pd.Series con índice de fechas.

    Nombres disponibles: 'pasajeros', 'champagne', 'spy'.
    """
    url, col_fecha, col_valor, freq, _ = DATASETS[nombre]
    DATOS.mkdir(exist_ok=True)
    fichero = DATOS / url.rsplit('/', 1)[-1]
    if not fichero.exists():
        _descargar(url, fichero)
    # dropna antes de convertir fechas: algunos CSV traen filas de pie de página que rompen el parseo
    df = pd.read_csv(fichero, index_col=col_fecha).dropna()
    df.index = pd.to_datetime(df.index)
    serie = df[col_valor] if col_valor else df.iloc[:, 0]
    serie = serie.astype(float).rename(nombre)
    if freq:
        serie = serie.asfreq(freq)
    serie.index.name = 'fecha'
    return serie


def cargar_macro() -> pd.DataFrame:
    """Datos macroeconómicos trimestrales de EE. UU. (1957-2013) del curso, ya preparados:

    - crecimiento_pib: crecimiento trimestral del PIB real (diferencia del logaritmo)
    - diferencial: diferencial de tipos 10 años - 3 meses (GS10 - TB3MS), un indicador adelantado clásico
    """
    url = _URL + 'timeseries/us_macro_quarterly.xlsx'
    DATOS.mkdir(exist_ok=True)
    fichero = DATOS / 'us_macro_quarterly.xlsx'
    if not fichero.exists():
        _descargar(url, fichero)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')   # openpyxl avisa de una extensión de Excel que no usa
        df = pd.read_excel(fichero)
    anio_trim = df.iloc[:, 0].str.split(':', expand=True).astype(int)
    df.index = pd.PeriodIndex.from_fields(year=anio_trim[0], quarter=anio_trim[1], freq='Q').to_timestamp()
    df.index.name = 'fecha'
    datos = pd.DataFrame({'crecimiento_pib': 100 * np.log(df['GDPC96']).diff(),
                          'diferencial': df['GS10'] - df['TB3MS']}).dropna()
    return datos.asfreq('QS')


# ---------------------------------------------------------------------------
# Preparación
# ---------------------------------------------------------------------------
def revisar_serie(serie: pd.Series) -> pd.DataFrame:
    """Resumen rápido de lo que hay que comprobar antes de modelar."""
    freq = serie.index.freqstr or pd.infer_freq(serie.index)
    resumen = {
        'observaciones': len(serie),
        'desde': serie.index.min().date(),
        'hasta': serie.index.max().date(),
        'frecuencia': freq or 'irregular (¡revisar!)',
        'nulos': int(serie.isna().sum()),
        'fechas duplicadas': int(serie.index.duplicated().sum()),
        'mínimo': serie.min(),
        'máximo': serie.max(),
        'todos positivos': bool((serie > 0).all()),
    }
    return pd.DataFrame.from_dict(resumen, orient='index', columns=['valor'])


def dividir(serie: pd.Series, n_test: int) -> tuple[pd.Series, pd.Series]:
    """Separa en entrenamiento y prueba respetando el orden temporal (la prueba son las últimas n_test)."""
    return serie.iloc[:-n_test], serie.iloc[-n_test:]


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def metricas(real, previsto) -> dict:
    """MAE, RMSE, MAPE y sMAPE (estas dos en %)."""
    real, previsto = np.asarray(real, float), np.asarray(previsto, float)
    err = real - previsto
    return {
        'MAE': np.mean(np.abs(err)),
        'RMSE': np.sqrt(np.mean(err ** 2)),
        'MAPE %': 100 * np.mean(np.abs(err) / np.abs(real)),
        'sMAPE %': 100 * np.mean(2 * np.abs(err) / (np.abs(real) + np.abs(previsto))),
    }


def tabla_metricas(real, previsiones: dict, ordenar_por: str = 'RMSE') -> pd.DataFrame:
    """Tabla comparativa: una fila por modelo, ordenada de mejor a peor."""
    filas = {nombre: metricas(real, p) for nombre, p in previsiones.items()}
    return pd.DataFrame(filas).T.sort_values(ordenar_por).round(2)


def mejora_vs(tabla: pd.DataFrame, referencia: str, metrica: str = 'RMSE') -> pd.DataFrame:
    """Añade a una tabla de métricas la columna '% mejora vs <referencia>'.

    Positivo = el modelo se equivoca menos que la referencia; negativo = peor que la referencia.
    """
    tabla = tabla.copy()
    tabla[f'% mejora vs {referencia}'] = (100 * (1 - tabla[metrica] / tabla.loc[referencia, metrica])).round(1)
    return tabla


# ---------------------------------------------------------------------------
# Previsiones base (la vara de medir)
# ---------------------------------------------------------------------------
def _indice_futuro(train: pd.Series, h: int) -> pd.Index:
    freq = None
    if isinstance(train.index, pd.DatetimeIndex):
        freq = train.index.freq or pd.infer_freq(train.index)
    if freq is None:  # fechas irregulares (p. ej. bolsa) o índice sin fechas: usamos posiciones
        return pd.RangeIndex(len(train), len(train) + h)
    return pd.date_range(train.index[-1], periods=h + 1, freq=freq)[1:]


def prevision_ingenua(train: pd.Series, h: int) -> pd.Series:
    """Repite el último valor conocido."""
    return pd.Series(train.iloc[-1], index=_indice_futuro(train, h))


def prevision_estacional(train: pd.Series, h: int, periodo: int) -> pd.Series:
    """Repite el valor del mismo momento del ciclo anterior (p. ej. el mismo mes del año pasado)."""
    ultimos = train.iloc[-periodo:].to_numpy()
    return pd.Series(np.resize(ultimos, h), index=_indice_futuro(train, h))


def prevision_media(train: pd.Series, h: int) -> pd.Series:
    """Repite la media de todo el histórico."""
    return pd.Series(train.mean(), index=_indice_futuro(train, h))


def prevision_deriva(train: pd.Series, h: int) -> pd.Series:
    """Prolonga la recta que une el primer y el último valor (tendencia media del histórico)."""
    pendiente = (train.iloc[-1] - train.iloc[0]) / (len(train) - 1)
    return pd.Series(train.iloc[-1] + pendiente * np.arange(1, h + 1), index=_indice_futuro(train, h))


# ---------------------------------------------------------------------------
# Validación walk-forward
# ---------------------------------------------------------------------------
def walk_forward(serie: pd.Series, prever, h: int, n_cortes: int, paso: int | None = None) -> pd.DataFrame:
    """Evalúa un método repitiendo "entreno con el pasado → preveo h pasos" en varios cortes.

    prever(train, h) debe devolver h valores previstos.
    Los cortes son los últimos `n_cortes` puntos de origen, separados `paso` observaciones (por defecto h).
    Devuelve una fila de métricas por corte.
    """
    paso = paso or h
    filas = []
    for k in range(n_cortes, 0, -1):
        fin_train = len(serie) - h - (k - 1) * paso
        train, test = serie.iloc[:fin_train], serie.iloc[fin_train:fin_train + h]
        filas.append({'origen': train.index[-1], **metricas(test, prever(train, h))})
    return pd.DataFrame(filas).set_index('origen')


def comparar_walk_forward(serie: pd.Series, metodos: dict, h: int, n_cortes: int,
                          paso: int | None = None, ordenar_por: str = 'RMSE') -> pd.DataFrame:
    """Media de las métricas walk-forward de varios métodos, ordenada de mejor a peor."""
    filas = {nombre: walk_forward(serie, f, h, n_cortes, paso).mean() for nombre, f in metodos.items()}
    return pd.DataFrame(filas).T.sort_values(ordenar_por).round(2)


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------
def grafico_prevision(train: pd.Series, test: pd.Series | None = None, previsiones: dict | None = None,
                      titulo: str = '', ultimos: int | None = None, ax=None):
    """Histórico, valores reales de prueba y una o varias previsiones en el mismo gráfico."""
    if ax is None:
        _, ax = plt.subplots(figsize=(13, 4.5))
    hist = train.iloc[-ultimos:] if ultimos else train
    ax.plot(hist.index, hist, color='0.35', label='histórico')
    if test is not None:
        ax.plot(test.index, test, color='black', lw=2, label='real')
    for nombre, p in (previsiones or {}).items():
        idx = test.index if test is not None and len(p) == len(test) else p.index
        ax.plot(idx, np.asarray(p), '--', lw=2, label=nombre)
    ax.set_title(titulo, loc='left')
    ax.legend(loc='upper left', fontsize=9)
    return ax


# ---------------------------------------------------------------------------
# Machine learning con retardos
# ---------------------------------------------------------------------------
def tabla_retardos(z, T: int, Ty: int = 1):
    """Convierte una serie en tabla supervisada.

    X: ventanas de T valores consecutivos; Y: los Ty valores siguientes a cada ventana.
    Solo se crean filas cuyo objetivo está completo dentro de z (así no se cuela el futuro).
    """
    z = np.asarray(z, dtype=float)
    n = len(z) - T - Ty + 1
    X = np.array([z[i:i + T] for i in range(n)])
    Y = np.array([z[i + T:i + T + Ty] for i in range(n)])
    return X, Y


def prevedor_ml(crear_modelo, T: int = 12, estrategia: str = 'recursiva', log: bool = False,
                diferenciar: bool = False):
    """Devuelve prever(train, h) para cualquier modelo de scikit-learn (o con .fit/.predict).

    crear_modelo: función sin argumentos que devuelve un modelo nuevo, p. ej. LinearRegression
    T: número de valores pasados que ve el modelo (ventana)
    estrategia: 'recursiva' (prevé 1 paso y realimenta su previsión) o 'directa' (prevé los h pasos de golpe)
    log / diferenciar: transformaciones que se aplican antes y se deshacen al final
    """
    def prever(train, h):
        y = np.asarray(train, dtype=float)
        z = np.log(y) if log else y
        ultimo = z[-1]
        if diferenciar:
            z = np.diff(z)
        if estrategia == 'recursiva':
            X, Y = tabla_retardos(z, T, 1)
            modelo = crear_modelo().fit(X, Y.ravel())
            ventana, pred = list(z[-T:]), []
            for _ in range(h):
                p = float(np.ravel(modelo.predict(np.array(ventana[-T:]).reshape(1, -1)))[0])
                pred.append(p)
                ventana.append(p)
            pred = np.array(pred)
        elif estrategia == 'directa':
            X, Y = tabla_retardos(z, T, h)
            modelo = crear_modelo().fit(X, Y)
            pred = np.ravel(modelo.predict(z[-T:].reshape(1, -1)))
        else:
            raise ValueError("estrategia debe ser 'recursiva' o 'directa'")
        if diferenciar:
            pred = ultimo + np.cumsum(pred)
        return np.exp(pred) if log else pred
    return prever


def cargar_rossmann(tienda: int = 1) -> pd.DataFrame:
    """Ventas diarias de una tienda de Rossmann (cadena alemana de droguerías, 2013-2015), del curso.

    Columnas: ventas, abierta (0/1), promo (0/1), festivo_escolar (0/1), festivo_estatal (0/1).
    Todas salvo `ventas` se conocen de antemano, así que sirven como regresores para prever.
    """
    url = _URL + 'timeseries/rossmann_train.csv'
    DATOS.mkdir(exist_ok=True)
    fichero = DATOS / 'rossmann_train.csv'
    if not fichero.exists():
        _descargar(url, fichero)
    cols = ['Store', 'Date', 'Sales', 'Open', 'Promo', 'StateHoliday', 'SchoolHoliday']
    df = pd.read_csv(fichero, usecols=cols, dtype={'StateHoliday': str}, parse_dates=['Date'])
    df = df[df['Store'] == tienda].set_index('Date').sort_index()
    datos = pd.DataFrame({'ventas': df['Sales'].astype(float),
                          'abierta': df['Open'],
                          'promo': df['Promo'],
                          'festivo_escolar': df['SchoolHoliday'].astype(int),
                          'festivo_estatal': (df['StateHoliday'] != '0').astype(int)})
    datos.index.name = 'fecha'
    return datos.asfreq('D')


# ---------------------------------------------------------------------------
# Prophet
# ---------------------------------------------------------------------------
def prevedor_prophet(modo: str = 'additive', regresores: list | None = None, datos_regresores: pd.DataFrame | None = None,
                     intervalo: bool = False, **opciones):
    """Devuelve prever(train, h) con Prophet.

    modo: 'additive' o 'multiplicative' (estacionalidad que crece con el nivel)
    regresores: columnas de `datos_regresores` (DataFrame con índice de fechas que cubre también el futuro)
                cuyo valor futuro se conoce: promociones, festivos, días de cierre, precio fijado...
    intervalo: si True, devuelve un DataFrame con previsión, inferior y superior (80 % por defecto)
    opciones: cualquier argumento de Prophet (p. ej. changepoint_prior_scale, yearly_seasonality)
    """
    import logging
    logging.getLogger('cmdstanpy').disabled = True          # Prophet escribe mucho por pantalla
    logging.getLogger('prophet').setLevel(logging.ERROR)
    logging.getLogger('prophet.plot').disabled = True       # aviso inofensivo: sin plotly no hay gráficos interactivos
    from prophet import Prophet

    def prever(train, h):
        df = pd.DataFrame({'ds': train.index, 'y': np.asarray(train, dtype=float)})
        modelo = Prophet(seasonality_mode=modo, **opciones)
        for r in regresores or []:
            modelo.add_regressor(r)
            df[r] = datos_regresores.loc[train.index, r].to_numpy()
        freq = train.index.freq or pd.infer_freq(train.index)
        if freq is None:   # fechas irregulares (bolsa): días hábiles
            futuro = pd.bdate_range(train.index[-1], periods=h + 1)[1:]
        else:
            futuro = pd.date_range(train.index[-1], periods=h + 1, freq=freq)[1:]
        df_futuro = pd.DataFrame({'ds': futuro})
        for r in regresores or []:
            df_futuro[r] = datos_regresores.reindex(futuro)[r].to_numpy()
        pred = modelo.fit(df).predict(df_futuro)
        if intervalo:
            return pd.DataFrame({'prevision': pred['yhat'].to_numpy(), 'inferior': pred['yhat_lower'].to_numpy(),
                                 'superior': pred['yhat_upper'].to_numpy()}, index=futuro)
        return pred['yhat'].to_numpy()
    return prever


# ---------------------------------------------------------------------------
# Redes neuronales (Keras) con interfaz fit/predict, para usar con prevedor_ml
# ---------------------------------------------------------------------------
class RedKeras:
    """Red neuronal pequeña con interfaz de scikit-learn (fit/predict), para usar con prevedor_ml.

    tipo: 'mlp' (capa densa), 'cnn' (convolución 1D) o 'lstm' (recurrente)
    - Escala entradas y salidas con la media/desviación del entrenamiento.
    - Para de entrenar cuando deja de mejorar en una validación = último 20 % del entrenamiento (nunca la prueba).
    - Fija la semilla de Keras 3 (np.random.seed + tf.random.set_seed ya no bastan).
    """

    def __init__(self, tipo: str = 'mlp', unidades: int = 32, epocas: int = 300, paciencia: int = 30, semilla: int = 0):
        self.tipo, self.unidades, self.epocas, self.paciencia, self.semilla = tipo, unidades, epocas, paciencia, semilla

    def _construir(self, T, salidas):
        import tensorflow as tf
        L = tf.keras.layers
        if self.tipo == 'mlp':
            capas = [L.Input((T,)), L.Dense(self.unidades, activation='relu')]
        elif self.tipo == 'cnn':   # Flatten conserva el orden temporal (GlobalMaxPooling lo pierde y aquí iba mucho peor)
            capas = [L.Input((T, 1)), L.Conv1D(16, 3, activation='relu'), L.Flatten()]
        elif self.tipo == 'lstm':
            capas = [L.Input((T, 1)), L.LSTM(self.unidades)]
        else:
            raise ValueError("tipo debe ser 'mlp', 'cnn' o 'lstm'")
        modelo = tf.keras.Sequential(capas + [L.Dense(salidas)])
        modelo.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss='mse')
        return modelo

    def _entrada(self, X):
        X = (X - self.mx) / self.sx
        return X if self.tipo == 'mlp' else X[..., None]

    def fit(self, X, Y):
        import tensorflow as tf
        tf.keras.utils.set_random_seed(self.semilla)
        Y = Y.reshape(len(Y), -1)
        self.mx, self.sx = X.mean(), X.std() + 1e-12
        self.my, self.sy = Y.mean(), Y.std() + 1e-12
        self.modelo = self._construir(X.shape[1], Y.shape[1])
        parar = tf.keras.callbacks.EarlyStopping(patience=self.paciencia, restore_best_weights=True)
        self.modelo.fit(self._entrada(X), (Y - self.my) / self.sy, epochs=self.epocas, validation_split=0.2,
                        shuffle=False, callbacks=[parar], verbose=0)
        return self

    def predict(self, X):
        p = self.modelo.predict(self._entrada(X), verbose=0) * self.sy + self.my
        return p[:, 0] if p.shape[1] == 1 else p


def preparar_tensorflow():
    """Silencia TensorFlow, usa 1 hilo (no satura el ordenador) y hace los resultados repetibles."""
    import os
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    return tf


# ---------------------------------------------------------------------------
# Volatilidad (GARCH y referencias)
# ---------------------------------------------------------------------------
def rentabilidades(precios: pd.Series) -> pd.Series:
    """Rentabilidad logarítmica diaria en %: 100 · diff(log precio). La escala en % evita problemas al ajustar GARCH."""
    return (100 * np.log(precios).diff()).dropna().rename('rentabilidad %')


def volatilidad_walk_forward(rent: pd.Series, n_test: int, metodo: str = 'garch', dist: str = 'normal',
                             ventana: int = 20, lam: float = 0.94, reajuste: int = 20) -> pd.Series:
    """Previsión de la volatilidad (desviación típica) de MAÑANA para cada uno de los últimos n_test días.

    Cada previsión solo usa datos hasta el día anterior. metodo:
    - 'historica': desviación típica de todo el pasado (volatilidad constante)
    - 'movil':     desviación típica de los últimos `ventana` días
    - 'ewma':      media exponencial de los cuadrados (RiskMetrics, lam=0,94)
    - 'arch' / 'garch': ARCH(1) / GARCH(1,1) de la librería arch, con dist 'normal' o 't'. Los parámetros se
      reestiman cada `reajuste` días; entre medias se actualiza la volatilidad con los datos nuevos.
    """
    corte = len(rent) - n_test
    fechas = rent.index[corte:]
    if metodo == 'historica':
        return pd.Series([rent.iloc[:i].std() for i in range(corte, len(rent))], index=fechas, name=metodo)
    if metodo == 'movil':
        return rent.rolling(ventana).std().shift(1).iloc[corte:].rename(metodo)
    if metodo == 'ewma':
        var = np.empty(len(rent))
        var[0] = rent.iloc[:ventana].var()
        for i in range(1, len(rent)):
            var[i] = lam * var[i - 1] + (1 - lam) * rent.iloc[i - 1] ** 2
        return pd.Series(np.sqrt(var), index=rent.index).iloc[corte:].rename(metodo)
    if metodo not in ('arch', 'garch'):
        raise ValueError("metodo: 'historica', 'movil', 'ewma', 'arch' o 'garch'")
    from arch import arch_model
    trozos = []
    for ini in range(corte, len(rent), reajuste):
        modelo = arch_model(rent, vol=metodo.upper(), p=1, q=0 if metodo == 'arch' else 1, dist=dist)
        ajuste = modelo.fit(last_obs=rent.index[ini], disp='off')          # parámetros: solo datos anteriores a `ini`
        prev = ajuste.forecast(start=rent.index[ini - 1], horizon=1, reindex=False).variance.iloc[:reajuste, 0]
        trozos.append(prev)
    var = pd.concat(trozos).iloc[:n_test]                                  # fila con origen t = previsión para t+1
    return pd.Series(np.sqrt(var.to_numpy()), index=fechas, name=metodo)


def cuantil_estandarizado(nivel: float = 0.05, nu: float | None = None) -> float:
    """Cuantil inferior de una normal (nu=None) o de una t de Student con varianza 1 (nu grados de libertad)."""
    from scipy import stats
    if nu is None:
        return stats.norm.ppf(nivel)
    return stats.t.ppf(nivel, nu) * np.sqrt((nu - 2) / nu)


def evaluar_volatilidad(real: pd.Series, previsiones: dict, nivel: float = 0.05, nu: dict | None = None) -> pd.DataFrame:
    """Compara previsiones de volatilidad con las rentabilidades reales.

    - QLIKE: error recomendado para volatilidad. Solo sirve para comparar (menor = mejor; puede ser negativo).
      Castiga sobre todo prever calma y que llegue tormenta.
    - % fallos VaR: % de días en que la pérdida supera el VaR al `nivel` (debería ser ≈ nivel·100).
    - Fallos seguidos: días de fallo justo después de otro fallo (con un buen modelo, casi ninguno).
    nu: {nombre: grados de libertad} para los modelos con t de Student (cambia el cuantil del VaR).
    """
    nu = nu or {}
    filas = {}
    for nombre, sigma in previsiones.items():
        sigma = sigma.reindex(real.index)
        var, r2 = sigma ** 2, real ** 2
        fallo = real < cuantil_estandarizado(nivel, nu.get(nombre)) * sigma
        filas[nombre] = {'QLIKE': (np.log(var) + r2 / var).mean(),     # admite días con rentabilidad 0
                         f'% fallos VaR {nivel:.0%}': 100 * fallo.mean(),
                         'fallos seguidos': int((fallo & fallo.shift(1, fill_value=False)).sum())}
        for anio, f in fallo.groupby(real.index.year):
            filas[nombre][f'% fallos {anio}'] = 100 * f.mean()
    return pd.DataFrame(filas).T.sort_values('QLIKE')


# ---------------------------------------------------------------------------
# Prevedores clásicos (notebooks 04 y 05) y evaluación de candidatos (plantilla)
# ---------------------------------------------------------------------------
def prevedor_ets(tendencia: str | None = None, estacionalidad: str | None = None, periodo: int | None = None,
                 amortiguada: bool = False):
    """prever(train, h) con suavizado exponencial (SES, Holt, Holt-Winters) de statsmodels."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    def prever(train, h):
        datos = train if getattr(train.index, 'freq', None) else train.reset_index(drop=True)
        modelo = ExponentialSmoothing(datos, trend=tendencia, seasonal=estacionalidad, seasonal_periods=periodo,
                                      damped_trend=amortiguada, initialization_method='estimated').fit()
        return np.asarray(modelo.forecast(h))
    return prever


def prevedor_arima(periodo: int = 1, log: bool = False):
    """prever(train, h) con pmdarima.auto_arima. periodo > 1 activa la parte estacional (SARIMA)."""
    import pmdarima as pm

    def prever(train, h):
        y = np.log(train.to_numpy()) if log else train.to_numpy()     # .to_numpy(): evita fallos con fechas sin frecuencia
        modelo = pm.auto_arima(y, seasonal=periodo > 1, m=periodo, suppress_warnings=True, error_action='ignore')
        p = modelo.predict(h)
        return np.exp(p) if log else p
    return prever


def promedio(*prevedores):
    """prever(train, h) que promedia las previsiones de varios prevedores (combinar suele reducir el error)."""
    def prever(train, h):
        return np.mean([np.asarray(f(train, h), dtype=float) for f in prevedores], axis=0)
    return prever


def no_negativos(prever):
    """prever(train, h) que recorta a 0 las previsiones negativas (ventas, demanda: no pueden ser < 0)."""
    def prever_recortado(train, h):
        return np.clip(np.asarray(prever(train, h), dtype=float), 0, None)
    return prever_recortado


def metodos_candidatos(serie: pd.Series, periodo: int = 1, incluir_prophet: bool = False, incluir_redes: bool = False,
                       regresores: list | None = None, datos_regresores: pd.DataFrame | None = None) -> dict:
    """Arma el diccionario de métodos a comparar según la serie: bases, ETS, ARIMA, ML y (opcional) Prophet y redes.

    Las variantes con log/multiplicativas solo se incluyen si la serie es siempre positiva.
    Los nombres de las previsiones base empiezan por 'base:' (la mejor de ellas será la referencia).
    Si la serie nunca es negativa, las previsiones de los modelos se recortan a 0.
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor
    positiva = bool((serie > 0).all())
    estacional = periodo > 1 and len(serie) >= 3 * periodo
    m = {'base: ingenua': prevision_ingenua, 'base: media': prevision_media, 'base: deriva': prevision_deriva}
    if estacional:
        m['base: estacional'] = lambda t, h: prevision_estacional(t, h, periodo=periodo)
    # suavizado exponencial (notebook 04)
    m['SES'] = prevedor_ets()
    m['Holt amortiguado'] = prevedor_ets('add', amortiguada=True)
    if estacional:
        m['Holt-Winters aditivo'] = prevedor_ets('add', 'add', periodo, amortiguada=True)
        if positiva:
            m['Holt-Winters multiplicativo'] = prevedor_ets('add', 'mul', periodo, amortiguada=True)
    # ARIMA (notebook 05): con periodos largos (52, 365) auto_arima estacional es lentísimo
    p_arima = periodo if estacional and periodo <= 24 else 1
    m['auto_arima'] = prevedor_arima(p_arima)
    if positiva:
        m['auto_arima + log'] = prevedor_arima(p_arima, log=True)
    # machine learning con retardos (notebook 07)
    T = periodo if periodo > 1 else 10
    m['Lineal (retardos)'] = prevedor_ml(LinearRegression, T, 'recursiva', log=positiva, diferenciar=True)
    m['Random Forest (retardos)'] = prevedor_ml(lambda: RandomForestRegressor(200, random_state=0, n_jobs=1), T,
                                                'recursiva', log=positiva, diferenciar=True)
    # Prophet (notebook 08) y redes (notebook 09): opcionales porque son lentos
    if incluir_prophet:
        modo = 'multiplicative' if positiva and estacional else 'additive'
        m['Prophet'] = prevedor_prophet(modo)
        if regresores:
            m['Prophet + regresores'] = prevedor_prophet(modo, regresores=regresores, datos_regresores=datos_regresores)
    if incluir_redes:
        m['Red MLP (retardos)'] = prevedor_ml(lambda: RedKeras('mlp'), T, 'recursiva', log=positiva, diferenciar=True)
    if (serie >= 0).all():
        m = {n: f if n.startswith('base:') else no_negativos(f) for n, f in m.items()}
    return m


def evaluar_candidatos(serie: pd.Series, metodos: dict, h: int, n_cortes: int, metrica: str = 'RMSE',
                       paso: int | None = None, avisar: bool = True):
    """Walk-forward de todos los métodos, sin pararse si alguno falla.

    Devuelve (resumen, detalle):
    - resumen: métricas medias + '% mejora vs referencia' + 'gana en (cortes)', ordenado de mejor a peor.
      La referencia es la mejor previsión base (métodos cuyo nombre empieza por 'base:').
    - detalle: la métrica de cada método en cada corte (para ver la estabilidad).
    """
    import time
    import warnings
    medias, detalle, tiempos = {}, {}, {}
    for nombre, prever in metodos.items():
        inicio = time.time()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                cortes = walk_forward(serie, prever, h, n_cortes, paso)
        except Exception as e:                          # un método que falla no debe tirar toda la comparación
            if avisar:
                print(f'  ✗ {nombre}: falló ({type(e).__name__}: {str(e)[:80]}) -> se omite')
            continue
        if not np.isfinite(cortes[metrica]).all():
            if avisar:
                print(f'  ✗ {nombre}: devolvió valores no válidos -> se omite')
            continue
        medias[nombre], detalle[nombre], tiempos[nombre] = cortes.mean(), cortes[metrica], time.time() - inicio
    resumen = pd.DataFrame(medias).T
    detalle = pd.DataFrame(detalle)
    bases = [n for n in resumen.index if n.startswith('base:')]
    referencia = resumen.loc[bases, metrica].idxmin()
    resumen['% mejora vs referencia'] = 100 * (1 - resumen[metrica] / resumen.loc[referencia, metrica])
    resumen['gana en (cortes)'] = [f"{int((detalle[n] < detalle[referencia]).sum())}/{len(detalle)}"
                                   for n in resumen.index]
    resumen['segundos'] = pd.Series(tiempos)
    resumen = resumen.sort_values(metrica).round(2)
    resumen.attrs['referencia'] = referencia
    return resumen, detalle


def indice_futuro(serie: pd.Series, h: int) -> pd.Index:
    """Fechas de los h periodos siguientes al final de la serie.

    Con fechas irregulares (bolsa) usa días hábiles de lunes a viernes (aproximado: no conoce los festivos).
    """
    idx = _indice_futuro(serie, h)
    if isinstance(serie.index, pd.DatetimeIndex) and not isinstance(idx, pd.DatetimeIndex):
        idx = pd.bdate_range(serie.index[-1], periods=h + 1)[1:]
    return idx


def con_boxcox(prever, lam: float):
    """prever(train, h) que transforma la serie con Box-Cox antes de prever y deshace la transformación al final.

    lam = 0 es el logaritmo; lam = 0,5 se parece a la raíz cuadrada; lam = 1 no cambia la forma. Serie > 0.
    """
    from scipy.special import boxcox, inv_boxcox

    def prever_transformado(train, h):
        z = pd.Series(boxcox(train.to_numpy(dtype=float), lam), index=train.index)
        return inv_boxcox(np.asarray(prever(z, h), dtype=float), lam)
    return prever_transformado
