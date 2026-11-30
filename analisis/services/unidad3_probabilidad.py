"""3. Conteo y Probabilidad over the work table of 1. Preparación (the same one 2. Descriptiva uses).

The experiment is choosing one row of the work table at random: Ω are all its rows and the probability of
an event is len(evento) / len(omega). The user defines B ("éxito": column == value) and A (column == value)
with selectors. Sections:
- Part 2 topics 2. Descriptiva lacks: 2.1, 2.2.1, 2.2.3, 2.3.2 to 2.3.5, 2.4.1 and 2.4.2 (population
  measures, ddof=0), each with its chart drawn only when requested.
- Part 3: 3.1 sets, 3.2 contingency G × B and conditionals, 3.3 counting with math.comb, 3.4 simulation
  with rng = np.random.default_rng(semilla).
Every check raises ValueError with a Spanish message shown to the user.
"""
import json
import math
import re

import numpy as np
import pandas as pd
from scipy import stats

from . import graficos
from .unidad2_descriptiva import formato, numerica, _con_dato, columnas_numericas, columnas_agrupacion

SEMILLA_DEFECTO = 12345
EXTRACCIONES = 10_000
CASOS_CONTEO = (2, 5)
MAX_CATEGORIAS = 20  # more distinct values than this is not a category scale
AVISO_EVENTOS = 'Primero definí los eventos A y B en la página principal de 3. Conteo y Probabilidad.'
SIN_VALOR = '—'

# Result sections in page and report order. 'campos': (POST field, option list, label); option lists:
# 'agrupables' categorical columns, 'numericas' numeric columns, 'escala' columns with few categories,
# 'orden' a text field. 'evento': needs A and B. 'grafico': text of its chart button (None: no chart).
SECCIONES = [
    {'accion': 'proporcion', 'pagina': 'descriptiva', 'id': 'ProporcionB',
     'titulo': 'Proporción de B', 'boton': 'Calcular', 'evento': True, 'grafico': 'Gráfico de barras',
     'texto': 'Proporción de filas con B en toda la tabla y dentro de cada categoría de una columna de grupo.',
     'campos': [('columna', 'agrupables', 'Columna de grupo (categórica)')]},
    {'accion': 'acumuladas', 'pagina': 'descriptiva', 'id': 'Acumuladas',
     'titulo': 'Frecuencias acumuladas', 'boton': 'Calcular', 'evento': False, 'grafico': 'Gráfico de barras',
     'texto': 'Frecuencias absolutas (fi), relativas (hi) y acumuladas (Fi, Hi) en el orden de la escala. '
              'Escribí las categorías de menor a mayor separadas por comas; vacío = orden alfabético o numérico.',
     'campos': [('columna', 'escala', 'Columna con categorías'), ('opcion', 'orden', 'Orden de la escala')]},
    {'accion': 'sturges', 'pagina': 'descriptiva', 'id': 'Sturges',
     'titulo': 'Tabla agrupada en clases (regla de Sturges)', 'boton': 'Calcular', 'evento': False,
     'grafico': 'Histograma',
     'texto': 'k = 1 + 3,322 · log10(N) clases (se redondea hacia arriba), amplitud = (máximo − mínimo) / k y la '
              'tabla con pd.cut(..., include_lowest=True).value_counts(sort=False).',
     'campos': [('columna', 'numericas', 'Columna numérica')]},
    {'accion': 'medidas_x', 'pagina': 'descriptiva', 'id': 'MedidasX',
     'titulo': 'Posición, dispersión, asimetría y atípicos', 'boton': 'Calcular', 'evento': False,
     'grafico': 'Diagrama de caja',
     'texto': 'Posición: media, mediana, moda, cuartiles y percentiles 10 y 90 · Dispersión: rango, RIC, varianza, '
              'desvío (poblacionales, ddof=0) y CV · Asimetría (scipy.stats.skew) · Atípicos: casos fuera de '
              'Q1 − 1,5 · RIC y Q3 + 1,5 · RIC.',
     'campos': [('columna', 'numericas', 'Columna numérica')]},
    {'accion': 'diferencia', 'pagina': 'descriptiva', 'id': 'DiferenciaGrupos',
     'titulo': 'Diferencia entre grupos', 'boton': 'Calcular', 'evento': False,
     'grafico': 'Diagramas de caja comparativos',
     'texto': 'Diferencia entre el grupo más alto y el más bajo, en unidades de la columna y en porcentaje, '
              'con la media y con la mediana.',
     'campos': [('columna', 'numericas', 'Columna numérica'), ('opcion', 'agrupables', 'Columna de grupo')]},
    {'accion': 'contingencia', 'pagina': 'descriptiva', 'id': 'Contingencia',
     'titulo': 'Tabla de contingencia', 'boton': 'Calcular', 'evento': False,
     'grafico': 'Gráfico de barras agrupadas',
     'texto': 'pd.crosstab(filas, columnas, margins=True) con totales y en porcentajes por columna '
              '(normalize=\'columns\').',
     'campos': [('columna', 'agrupables', 'Filas (categórica)'), ('opcion', 'agrupables', 'Columnas (categórica)')]},
    {'accion': 'conjuntos', 'pagina': 'eventos', 'id': 'Conjuntos',
     'titulo': 'Eventos como conjuntos', 'boton': 'Calcular', 'evento': True, 'grafico': None,
     'texto': 'Ω es el conjunto de índices de todas las filas (omega = set(df.index)); A y B son los índices de las '
              'filas donde ocurren. Cada probabilidad es len(evento) / len(omega). Se verifican la regla de la suma '
              'y una ley de De Morgan.',
     'campos': []},
    {'accion': 'condicional', 'pagina': 'eventos', 'id': 'Condicional',
     'titulo': 'Contingencia G × B y probabilidad condicional', 'boton': 'Calcular', 'evento': True,
     'grafico': None,
     'texto': 'G es la columna del evento A. pd.crosstab de G × B con totales; conjuntas (normalize=True) y '
              'condicionales por fila (normalize=\'index\') y por columna (normalize=\'columns\'). '
              'P(B | A), P(B | Aᶜ), P(A | B) e independencia.',
     'campos': []},
    {'accion': 'conteo', 'pagina': 'conteo', 'id': 'Conteo',
     'titulo': 'Conteo sin reposición', 'boton': 'Calcular', 'evento': True, 'grafico': None,
     'texto': 'Se eligen al azar 2 y luego 5 filas distintas (sin reposición, sin orden): |Ω| = C(N, n) con '
              'math.comb y P(al menos un B) = 1 − C(N − K, n) / C(N, n), con K = filas con B.',
     'campos': []},
    {'accion': 'simulacion', 'pagina': 'conteo', 'id': 'Simulacion',
     'titulo': 'Simulación con reposición', 'boton': 'Calcular', 'evento': True,
     'grafico': 'Gráfico de convergencia',
     'texto': f'rng.choice sortea {EXTRACCIONES} filas con reposición usando la semilla de la página principal. '
              'Se estiman P(B) y P(B | A) y se comparan con los valores exactos.',
     'campos': []},
]
SECCION = {s['accion']: s for s in SECCIONES}
PAGINA_DE_ACCION = {s['accion']: s['pagina'] for s in SECCIONES}
FALTAN_COLUMNAS = {'agrupables': 'columnas categóricas para agrupar', 'numericas': 'columnas numéricas',
                   'escala': 'columnas con pocas categorías'}


def _prob(p):
    return f'{p:.4f}'


def _pct(x):
    return f'{x:.2f}%'


def _texto_valor(v):
    """Category label of a value: 3.0 -> '3', 2.5 -> '2.5', ' si ' -> 'si'."""
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)):
        v = float(v)
        return str(int(v)) if v.is_integer() else str(v)
    return str(v).strip()


def _tabla(encabezados, filas):
    return {'encabezados': list(encabezados), 'filas': [list(f) for f in filas]}


def _bloque(titulo='', lineas=(), tabla=None):
    return {'titulo': titulo, 'lineas': list(lineas), 'tabla': tabla}


def _es_identificador(tipos, columna):
    elegidos = (tipos or {}).get(columna) or []
    return 'Identificador' in ([elegidos] if isinstance(elegidos, str) else elegidos)


def _columna(df, columna):
    if columna not in df.columns:
        raise ValueError(f'La columna «{columna}» no está en la tabla de trabajo.')


def etiquetas(serie):
    """(labels, numbers): the values with data as text labels (index kept) and, for a numeric column,
    the same values as numbers (None otherwise)."""
    numeros = numerica(serie)
    if numeros is not None:
        return numeros.map(_texto_valor), numeros
    return _con_dato(serie).astype(str).str.strip(), None


def categorias(serie):
    """Distinct labels: numbers ascending, text in alphabetical order."""
    texto, numeros = etiquetas(serie)
    if numeros is not None:
        return [_texto_valor(v) for v in sorted(numeros.unique())]
    return sorted(texto.unique())


def _pocas_categorias(df, columna, tipos, para):
    """Labels of a column with 2 to MAX_CATEGORIAS repeated categories (events and scales)."""
    _columna(df, columna)
    if _es_identificador(tipos, columna):
        raise ValueError(f'«{columna}» es un Identificador: cada valor nombra un registro, no sirve para {para}.')
    texto, numeros = etiquetas(df[columna])
    distintos = texto.nunique()
    if distintos < 2:
        raise ValueError(f'«{columna}» tiene menos de 2 valores distintos: no sirve para {para}.')
    if distintos > MAX_CATEGORIAS or distintos == len(texto):
        raise ValueError(f'«{columna}» tiene demasiados valores distintos para {para}: elegí una columna '
                         f'categórica (hasta {MAX_CATEGORIAS} categorías).')
    return texto, numeros


def columnas_evento(df, tipos=None):
    """Work-table columns with few categories: the ones offered to define A and B and scales."""
    columnas = []
    for c in df.columns:
        try:
            _pocas_categorias(df, c, tipos, '')
        except ValueError:
            continue
        columnas.append(c)
    return columnas


def _numeros(df, columna, tipos, minimo=1):
    _columna(df, columna)
    if columna not in columnas_numericas(df, tipos):
        raise ValueError(f'«{columna}» no es una columna numérica: elegí una columna con números.')
    numeros = numerica(df[columna])
    if len(numeros) < minimo:
        raise ValueError(f'Se necesitan al menos {minimo} valores numéricos en «{columna}».')
    return numeros


def _categorica(df, columna, tipos):
    _columna(df, columna)
    if columna not in columnas_agrupacion(df, tipos):
        raise ValueError(f'«{columna}» no es una columna categórica para agrupar.')
    return etiquetas(df[columna])[0]


# --- Events A and B, and the seed ---

def estado_vacio():
    return {'evento': None, 'semilla': SEMILLA_DEFECTO, 'pedidos': []}


def validar_parte(df, tipos, datos, letra):
    """{'<letra>_columna', '<letra>_valor'} of one event ('b' or 'a') from the selectors (any dict-like)."""
    columna = (datos.get(f'{letra}_columna') or '').strip()
    valor = (datos.get(f'{letra}_valor') or '').strip()
    if not columna or not valor:
        raise ValueError(f'Elegí la columna y el valor del evento {letra.upper()}.')
    _pocas_categorias(df, columna, tipos, 'definir un evento')
    if valor not in categorias(df[columna]):
        raise ValueError(f'«{valor}» no es un valor de «{columna}».')
    return {f'{letra}_columna': columna, f'{letra}_valor': valor}


def validar_evento(df, tipos, datos):
    """{'b_columna', 'b_valor', 'a_columna', 'a_valor'} from the selectors (any dict-like)."""
    return {**validar_parte(df, tipos, datos, 'b'), **validar_parte(df, tipos, datos, 'a')}


def parte_vigente(estado, df, tipos, letra):
    """One saved event ('b' or 'a') if it still fits the current work table, else None. B alone is what
    4. Probabilidad y Teorema de Bayes shares with this module."""
    try:
        return validar_parte(df, tipos, estado.get('evento') or {}, letra)
    except ValueError:
        return None


def guardar_b(estado, df, tipos, datos):
    """Validate B alone and save it, keeping A as it is (B is shared with 4. Probabilidad y Teorema de Bayes)."""
    estado['evento'] = {**(estado.get('evento') or {}), **validar_parte(df, tipos, datos, 'b')}


def evento_vigente(estado, df, tipos):
    """The saved events if they still fit the current work table, else None."""
    if not estado.get('evento'):
        return None
    try:
        return validar_evento(df, tipos, estado['evento'])
    except ValueError:
        return None


def validar_semilla(texto):
    t = str(texto if texto is not None else '').strip()
    if not re.fullmatch(r'\d+', t):
        raise ValueError('La semilla debe ser un número entero mayor o igual a 0.')
    return int(t)


def guardar_semilla(estado, texto):
    """Validate the seed and save it (shared with 5. Variables Aleatorias Discretas y Modelos de Probabilidad)."""
    estado['semilla'] = validar_semilla(texto)


def _indices(df, columna, valor):
    texto = etiquetas(df[columna])[0]
    return set(texto.index[texto == valor])


def conjuntos(df, evento):
    """omega = set(df_pob.index), A and B as sets of row indices."""
    return (set(df.index), _indices(df, evento['a_columna'], evento['a_valor']),
            _indices(df, evento['b_columna'], evento['b_valor']))


def describir_parte(evento, letra):
    return f'{letra.upper()}: «{evento[f"{letra}_columna"]}» es «{evento[f"{letra}_valor"]}»'


def describir_evento(evento):
    return {letra: describir_parte(evento, letra) for letra in ('b', 'a')}


def contexto_eventos(estado, df, tipos):
    """Selectors of the main page: event columns, their categories and the current choice."""
    columnas = columnas_evento(df, tipos)
    valores = {c: categorias(df[c]) for c in columnas}
    evento = evento_vigente(estado, df, tipos)
    sel = {}
    for letra in ('b', 'a'):
        # one event may be saved alone (B chosen in 4. Probabilidad y Teorema de Bayes): it stays selected
        parte = evento or parte_vigente(estado, df, tipos, letra)
        columna = parte[f'{letra}_columna'] if parte else (columnas[0] if columnas else '')
        sel[f'{letra}_columna'] = columna
        sel[f'{letra}_valores'] = valores.get(columna, [])
        sel[f'{letra}_valor'] = parte[f'{letra}_valor'] if parte else ''
    return {'eventos_columnas': columnas, 'eventos_categorias': valores, 'evento': evento,
            'evento_texto': describir_evento(evento) if evento else None, 'evento_sel': sel,
            'semilla': estado.get('semilla', SEMILLA_DEFECTO)}


def _con_evento(contexto):
    if contexto['evento'] is None:
        raise ValueError(AVISO_EVENTOS)
    return contexto['evento']


# --- 2.1 Proporción de B ---

def proporcion(df, tipos, contexto, columna, _opcion):
    evento = _con_evento(contexto)
    grupos = _categorica(df, columna, tipos)
    omega, _a, b = conjuntos(df, evento)
    es_b = pd.Series(df.index.isin(list(b)), index=df.index)
    resumen = es_b.loc[grupos.index].groupby(grupos).agg(['count', 'sum', 'mean'])
    filas = [[g, int(f['count']), int(f['sum']), _prob(f['mean'])] for g, f in resumen.iterrows()]
    return {'titulo': f'Proporción de B por «{columna}»', 'bloques': [
        _bloque('En la población', [f'P(B) = {len(b)} / {len(omega)} = {_prob(len(b) / len(omega))}']),
        _bloque(f'Dentro de cada categoría de «{columna}»', [],
                _tabla([columna, 'Filas', 'Filas con B', 'Proporción de B'], filas))],
        'dibujar': lambda: graficos.barras(list(resumen.index), resumen['mean'].tolist(),
                                           f'Proporción de B según {columna}', 'Proporción de B')}


# --- 2.2.1 Frecuencias acumuladas en el orden de la escala ---

def orden_escala(df, tipos, columna, opcion, para='una tabla por escala'):
    """Order of the categories: the one typed (comma separated, or a saved JSON list), every category once;
    empty = numbers ascending or text in alphabetical order. 'para' names the use in error messages."""
    _pocas_categorias(df, columna, tipos, para)
    cats = categorias(df[columna])
    texto = (opcion or '').strip()
    if not texto:
        return cats
    if texto.startswith('['):
        try:
            lista = [str(x) for x in json.loads(texto)]
        except ValueError:
            raise ValueError('El orden de la escala no es válido.')
    else:
        lista = [p.strip() for p in texto.split(',') if p.strip()]
    vistos = set()
    for c in lista:
        if c in vistos:
            raise ValueError(f'«{c}» está repetida en el orden de la escala.')
        vistos.add(c)
        if c not in cats:
            raise ValueError(f'«{c}» no es una categoría de «{columna}».')
    falta = next((c for c in cats if c not in vistos), None)
    if falta is not None:
        raise ValueError(f'Falta «{falta}» en el orden: nombrá cada categoría de «{columna}» una vez, '
                         'separadas por comas.')
    return lista


def acumuladas(df, tipos, _contexto, columna, opcion):
    orden = orden_escala(df, tipos, columna, opcion)
    texto, _numeros_col = _pocas_categorias(df, columna, tipos, 'una tabla por escala')
    fi = texto.value_counts().reindex(orden)
    total = int(fi.sum())
    hi = fi / total
    filas = [[c, int(fi[c]), _prob(hi[c]), int(f_acum), _prob(h_acum)]
             for c, f_acum, h_acum in zip(orden, fi.cumsum(), hi.cumsum())]
    return {'titulo': f'«{columna}» en el orden {" < ".join(orden)}', 'bloques': [
        _bloque('', [f'Filas con dato: {total} de {len(df)}'],
                _tabla([columna, 'fi', 'hi', 'Fi', 'Hi'], filas))],
        'dibujar': lambda: graficos.barras(orden, fi.tolist(), f'Frecuencias de {columna} (orden de la escala)')}


# --- 2.2.3 Sturges ---

def sturges(df, tipos, _contexto, columna, _opcion):
    x = _numeros(df, columna, tipos)
    n = len(x)
    minimo, maximo = float(x.min()), float(x.max())
    if minimo == maximo:
        raise ValueError(f'Todos los valores de «{columna}» son iguales: no se pueden armar clases.')
    k_crudo = 1 + 3.322 * math.log10(n)
    k = math.ceil(k_crudo)
    amplitud = (maximo - minimo) / k
    limites = [minimo + i * amplitud for i in range(k)] + [maximo]
    fi = pd.cut(x, bins=limites, include_lowest=True).value_counts(sort=False).tolist()
    filas, acumulada = [], 0
    for i, f in enumerate(fi):
        acumulada += int(f)
        etiqueta = ('[' if i == 0 else '(') + f'{formato(limites[i])}, {formato(limites[i + 1])}]'
        filas.append([etiqueta, int(f), _prob(f / n), acumulada])
    return {'titulo': f'«{columna}» agrupada en {k} clases', 'bloques': [
        _bloque('', [f'N = {n} · k = 1 + 3,322 · log10({n}) = {k_crudo:.2f} → k = {k} clases '
                     '(se redondea hacia arriba)',
                     f'Amplitud = (máximo − mínimo) / k = {formato(amplitud)}',
                     f'Límites: {" · ".join(formato(v) for v in limites)}'],
                _tabla(['Clase', 'fi', 'hi', 'Fi'], filas))],
        'dibujar': lambda: graficos.histograma(x.tolist(), limites, f'Histograma de {columna} (clases de Sturges)',
                                               columna)}


# --- 2.3.2 to 2.3.5 Measures of X (population, ddof=0) ---

def _asimetria(sesgo, media, mediana):
    if pd.isna(sesgo):
        return 'Asimetría: no se puede calcular (todos los valores son iguales).'
    signo = 'Asimetría positiva (cola hacia la derecha)' if sesgo > 0 else (
        'Asimetría negativa (cola hacia la izquierda)' if sesgo < 0 else 'Distribución simétrica')
    if media > mediana:
        relacion = 'la media es mayor que la mediana'
    elif media < mediana:
        relacion = 'la media es menor que la mediana'
    else:
        relacion = 'la media es igual a la mediana'
    coherente = (sesgo > 0 and media > mediana) or (sesgo < 0 and media < mediana) or (sesgo == 0 and media == mediana)
    lectura = 'como corresponde al signo' if coherente else 'no coincide con el signo (pasa con valores extremos)'
    return f'{signo}: {relacion} ({formato(media)} frente a {formato(mediana)}), {lectura}.'


def medidas_x(df, tipos, _contexto, columna, _opcion):
    x = _numeros(df, columna, tipos, minimo=2)
    n = len(x)
    media, mediana = float(x.mean()), float(x.median())
    q1, q2, q3 = (float(x.quantile(q)) for q in (0.25, 0.5, 0.75))
    ric = q3 - q1
    desvio = float(x.std(ddof=0))
    cv = _pct(desvio / media * 100) if media != 0 else SIN_VALOR
    sesgo = float(stats.skew(x))
    li, ls = q1 - 1.5 * ric, q3 + 1.5 * ric
    fuera = int(((x < li) | (x > ls)).sum())
    return {'titulo': f'«{columna}» (N = {n})', 'bloques': [
        _bloque('Posición', [
            f'Media: {formato(media)}', f'Mediana: {formato(mediana)}',
            f'Moda: {" · ".join(formato(float(m)) for m in x.mode())}',
            f'Q1 (25 %): {formato(q1)}', f'Q2 (50 %): {formato(q2)}', f'Q3 (75 %): {formato(q3)}',
            f'Percentil 10: {formato(float(x.quantile(0.1)))}', f'Percentil 90: {formato(float(x.quantile(0.9)))}']),
        _bloque('Dispersión (poblacional, ddof=0)', [
            f'Rango: {formato(float(x.max() - x.min()))}', f'Rango intercuartílico (RIC = Q3 − Q1): {formato(ric)}',
            f'Varianza poblacional (ddof=0): {formato(float(x.var(ddof=0)))}',
            f'Desvío estándar poblacional (ddof=0): {formato(desvio)}',
            f'Coeficiente de variación (ddof=0): {cv}']),
        _bloque('Asimetría', [
            f'Coeficiente de asimetría (scipy.stats.skew): {SIN_VALOR if pd.isna(sesgo) else f"{sesgo:.4f}"}',
            _asimetria(sesgo, media, mediana)]),
        _bloque('Valores atípicos', [
            f'Q1 − 1,5 · RIC = {formato(li)} · Q3 + 1,5 · RIC = {formato(ls)}',
            f'Casos fuera de los límites: {fuera} de {n} ({_pct(fuera / n * 100)})'])],
        'dibujar': lambda: graficos.cajas([x.tolist()], [columna], f'Diagrama de caja de {columna}', columna)}


# --- 2.4.1 Diferencia entre grupos ---

def diferencia(df, tipos, _contexto, columna, opcion):
    x = _numeros(df, columna, tipos)
    grupos = _categorica(df, opcion, tipos)
    comunes = x.index.intersection(grupos.index)
    por_grupo = x.loc[comunes].groupby(grupos.loc[comunes])
    tabla = por_grupo.agg(['count', 'mean', 'median'])
    if len(tabla) < 2:
        raise ValueError(f'«{opcion}» necesita al menos 2 grupos con datos en «{columna}».')
    lineas = []
    for nombre, clave in (('la media', 'mean'), ('la mediana', 'median')):
        serie = tabla[clave]
        mayor, menor = serie.idxmax(), serie.idxmin()
        d = float(serie[mayor] - serie[menor])
        pct = _pct(d / serie[menor] * 100) if serie[menor] != 0 else SIN_VALOR
        lineas.append(f'Con {nombre}: {mayor} − {menor} = {formato(d)} unidades de «{columna}» '
                      f'({pct} respecto de {menor})')
    if len(tabla) > 2:
        lineas.append('Con más de dos grupos se compara el de valor más alto con el de valor más bajo.')
    filas = [[g, int(f['count']), formato(float(f['mean'])), formato(float(f['median']))] for g, f in tabla.iterrows()]
    series = [grupo.tolist() for _g, grupo in por_grupo]
    return {'titulo': f'«{columna}» según «{opcion}»', 'bloques': [
        _bloque('', [], _tabla([opcion, 'Casos', 'Media', 'Mediana'], filas)), _bloque('Diferencia', lineas)],
        'dibujar': lambda: graficos.cajas(series, list(tabla.index), f'{columna} según {opcion}', columna)}


# --- 2.4.2 Tabla de contingencia ---

def _barras_agrupadas(tabla, titulo, eje_y):
    """Grouped bars: one group per row of 'tabla', one bar per column."""
    return graficos.barras_agrupadas([formato(f) for f in tabla.index],
                                     {formato(c): tabla[c].tolist() for c in tabla.columns}, titulo, eje_y)


def contingencia(df, tipos, _contexto, columna, opcion):
    if columna == opcion:
        raise ValueError('Elegí dos columnas distintas.')
    filas_cat = _categorica(df, columna, tipos)
    columnas_cat = _categorica(df, opcion, tipos)
    comunes = filas_cat.index.intersection(columnas_cat.index)
    f, c = filas_cat.loc[comunes], columnas_cat.loc[comunes]
    absolutas = pd.crosstab(f, c, margins=True, margins_name='Total')
    por_columna = pd.crosstab(f, c, margins=True, margins_name='Total', normalize='columns') * 100
    encabezados = [f'{columna} \\ {opcion}', *absolutas.columns]
    return {'titulo': f'«{columna}» × «{opcion}»', 'bloques': [
        _bloque('Frecuencias absolutas con totales', [],
                _tabla(encabezados, [[i, *(int(v) for v in fila)] for i, fila in absolutas.iterrows()])),
        _bloque('Porcentajes por columna', [],
                _tabla(encabezados, [[i, *(_pct(v) for v in fila)] for i, fila in por_columna.iterrows()]))],
        # normalize='columns' adds only the 'Total' column (no total row)
        'dibujar': lambda: _barras_agrupadas(por_columna.drop(columns='Total').T,
                                             f'{columna} dentro de cada categoría de {opcion}', '% por columna')}


# --- 3.1 Conjuntos ---

def _definicion(omega, a, b, evento):
    return (f'Ω = set(df.index): {len(omega)} filas · A = filas con «{evento["a_columna"]}» = '
            f'«{evento["a_valor"]}» ({len(a)}) · B = filas con «{evento["b_columna"]}» = «{evento["b_valor"]}» '
            f'({len(b)})')


def conjuntos_31(df, _tipos, contexto, _columna_, _opcion):
    evento = _con_evento(contexto)
    omega, a, b = conjuntos(df, evento)
    n = len(omega)
    eventos = (('B', 'B', b), ('A', 'A', a), ('A ∩ B', 'A & B', a & b), ('A ∪ B', 'A | B', a | b),
               ('Bᶜ', 'omega - B', omega - b), ('A − B', 'A - B', a - b))
    filas = [[f'P({nombre})', operacion, f'{len(s)} / {n}', _prob(len(s) / n)] for nombre, operacion, s in eventos]
    pa, pb, pab, punion = len(a) / n, len(b) / n, len(a & b) / n, len(a | b) / n
    suma = 'se verifica' if math.isclose(punion, pa + pb - pab) else 'no se verifica'
    izquierda, derecha = omega - (a | b), (omega - a) & (omega - b)
    morgan = 'se verifica (los dos conjuntos son iguales)' if izquierda == derecha else 'no se verifica'
    return {'titulo': 'Ω, A y B', 'bloques': [
        _bloque('', [_definicion(omega, a, b, evento)],
                _tabla(['Probabilidad', 'Operación con set', 'len(evento) / len(omega)', 'Valor'], filas)),
        _bloque('Verificaciones', [
            f'Regla de la suma: P(A ∪ B) = P(A) + P(B) − P(A ∩ B): {_prob(punion)} = {_prob(pa)} + {_prob(pb)} − '
            f'{_prob(pab)} → {suma}',
            f'De Morgan: (A ∪ B)ᶜ = Aᶜ ∩ Bᶜ: {len(izquierda)} = {len(derecha)} filas → {morgan}'])]}


# --- 3.2 Contingencia G × B y condicionales ---

def _cociente(texto, num, den):
    return f'{texto} = {num} / {den} = {_prob(num / den)}' if den else f'{texto}: no se puede calcular ({den} filas)'


def condicional(df, _tipos, contexto, _columna_, _opcion):
    evento = _con_evento(contexto)
    omega, a, b = conjuntos(df, evento)
    n = len(omega)
    g_col = evento['a_columna']
    g = etiquetas(df[g_col])[0]
    marca = pd.Series(np.where(df.index.isin(list(b)), 'B', 'Bᶜ'), index=df.index).loc[g.index]
    bloques = []
    for titulo, normalize in (('Frecuencias absolutas con totales', False), ('Conjuntas (normalize=True)', True),
                              ('Condicionales por fila (normalize=\'index\')', 'index'),
                              ('Condicionales por columna (normalize=\'columns\')', 'columns')):
        tabla = pd.crosstab(g, marca, margins=True, margins_name='Total', normalize=normalize)
        celda = (lambda v: int(v)) if normalize is False else _prob
        bloques.append(_bloque(titulo, [], _tabla([f'{g_col} \\ B', *tabla.columns],
                                                  [[i, *(celda(v) for v in f)] for i, f in tabla.iterrows()])))
    no_a = omega - a
    pa, pb, pab = len(a) / n, len(b) / n, len(a & b) / n
    p_b_a = len(a & b) / len(a)
    independientes = math.isclose(pab, pa * pb, abs_tol=1e-12)
    bloques.append(_bloque('Probabilidades condicionales', [
        _cociente('P(B | A) = |A ∩ B| / |A|', len(a & b), len(a)),
        _cociente('P(B | Aᶜ) = |Aᶜ ∩ B| / |Aᶜ|', len(no_a & b), len(no_a)),
        _cociente('P(A | B) = |A ∩ B| / |B|', len(a & b), len(b))]))
    bloques.append(_bloque('Independencia', [
        f'P(B | A) = {_prob(p_b_a)} frente a P(B) = {_prob(pb)}',
        f'P(A ∩ B) = {_prob(pab)} frente a P(A) · P(B) = {_prob(pa * pb)}',
        'A y B son independientes: saber que ocurrió A no cambia la probabilidad de B.' if independientes else
        'A y B no son independientes en esta población: saber que ocurrió A cambia la probabilidad de B.']))
    return {'titulo': f'G = «{g_col}» × B', 'bloques': bloques}


# --- 3.3 Conteo ---

def conteo(df, _tipos, contexto, _columna_, _opcion):
    evento = _con_evento(contexto)
    omega, _a, b = conjuntos(df, evento)
    n, k = len(omega), len(b)
    if n < max(CASOS_CONTEO):
        raise ValueError(f'Se necesitan al menos {max(CASOS_CONTEO)} filas en la tabla de trabajo para elegir '
                         f'{max(CASOS_CONTEO)} casos.')
    bloques = [_bloque('', [f'N = |Ω| = {n} filas · K = |B| = {k} filas con B'])]
    for m in CASOS_CONTEO:
        total, sin_b = math.comb(n, m), math.comb(n - k, m)
        bloques.append(_bloque(f'Se eligen {m} casos sin reposición', [
            f'|Ω| = C({n}, {m}) = {total}',
            f'Casos sin ningún B: C({n - k}, {m}) = {sin_b}',
            f'P(al menos un B) = 1 − C({n - k}, {m}) / C({n}, {m}) = {_prob(1 - sin_b / total)}']))
    return {'titulo': f'Muestras de {" y ".join(str(m) for m in CASOS_CONTEO)} filas', 'bloques': bloques}


# --- 3.4 Simulación ---

def simulacion(df, _tipos, contexto, _columna_, _opcion):
    evento = _con_evento(contexto)
    omega, a, b = conjuntos(df, evento)
    semilla = contexto['semilla']
    rng = np.random.default_rng(semilla)
    extracciones = rng.choice(df.index.to_numpy(), size=EXTRACCIONES, replace=True)
    en_b = np.isin(extracciones, list(b))
    en_a = np.isin(extracciones, list(a))
    exacta_b = len(b) / len(omega)
    lineas = [f'Semilla: {semilla} · rng = np.random.default_rng({semilla})',
              f'Extracciones con reposición: {EXTRACCIONES}',
              f'P(B) estimada = {_prob(en_b.mean())} · exacta = {_prob(exacta_b)}']
    exacta_b_a = _prob(len(a & b) / len(a))
    if en_a.any():
        lineas.append(f'P(B | A) estimada = {_prob(en_b[en_a].mean())} ({int(en_a.sum())} extracciones en A) · '
                      f'exacta = {exacta_b_a}')
    else:
        lineas.append(f'P(B | A) estimada: ninguna extracción cayó en A · exacta = {exacta_b_a}')
    acumulada = np.cumsum(en_b) / np.arange(1, EXTRACCIONES + 1)
    return {'titulo': f'{EXTRACCIONES} extracciones con semilla {semilla}', 'bloques': [_bloque('', lineas)],
            'dibujar': lambda: graficos.convergencia(acumulada, exacta_b, 'Frecuencia relativa acumulada de B')}


CALCULOS = {'proporcion': proporcion, 'acumuladas': acumuladas, 'sturges': sturges, 'medidas_x': medidas_x,
            'diferencia': diferencia, 'contingencia': contingencia, 'conjuntos': conjuntos_31,
            'condicional': condicional, 'conteo': conteo, 'simulacion': simulacion}


# --- Saved requests ---

def _contexto(estado, df, tipos):
    return {'evento': evento_vigente(estado, df, tipos), 'semilla': estado.get('semilla', SEMILLA_DEFECTO)}


def _buscar(estado, accion, columna, opcion):
    return next((p for p in estado['pedidos']
                 if (p['accion'], p['columna'], p['opcion']) == (accion, columna, opcion)), None)


def registrar(estado, df, tipos, datos):
    """Validate one request (any dict-like: the POST) and apply it to the saved state; ValueError otherwise."""
    accion = datos.get('accion', '')
    columna, opcion = datos.get('columna', '') or '', datos.get('opcion', '') or ''
    if accion == 'evento':
        estado['evento'] = validar_evento(df, tipos, datos)
    elif accion == 'semilla':
        guardar_semilla(estado, datos.get('semilla'))
    elif accion in CALCULOS:
        if accion == 'acumuladas':
            opcion = json.dumps(orden_escala(df, tipos, columna, opcion), ensure_ascii=False)
        CALCULOS[accion](df, tipos, _contexto(estado, df, tipos), columna, opcion)
        if _buscar(estado, accion, columna, opcion) is None:
            estado['pedidos'].append({'accion': accion, 'columna': columna, 'opcion': opcion, 'grafico': False})
    elif accion in ('quitar', 'grafico'):
        objetivo = datos.get('objetivo', '')
        pedido = _buscar(estado, objetivo, columna, opcion)
        if pedido is None:
            raise ValueError('No hay un resultado para limpiar.' if accion == 'quitar'
                             else 'Primero calculá el resultado.')
        if accion == 'quitar':
            estado['pedidos'].remove(pedido)
        elif not SECCION[objetivo]['grafico']:
            raise ValueError('Este resultado no tiene gráfico.')
        else:
            pedido['grafico'] = True
    else:
        raise ValueError('Acción desconocida.')


def seccion_de(datos):
    """Section where a request's error is shown."""
    accion = datos.get('accion', '')
    return datos.get('objetivo', '') if accion in ('quitar', 'grafico') else accion


def resultados(estado, df, tipos, pagina=None):
    """{action: [cards]} recalculated on the current table; a requested chart is drawn, requests that no longer
    fit the table (column gone, events undefined) are skipped."""
    contexto = _contexto(estado, df, tipos)
    tarjetas = {}
    for p in estado.get('pedidos', []):
        if p['accion'] not in CALCULOS or (pagina and PAGINA_DE_ACCION[p['accion']] != pagina):
            continue
        try:
            datos = CALCULOS[p['accion']](df, tipos, contexto, p['columna'], p['opcion'])
        except ValueError:
            continue
        dibujar = datos.pop('dibujar', None)
        datos.update(p, imagen=dibujar() if p['grafico'] and dibujar else None)
        tarjetas.setdefault(p['accion'], []).append(datos)
    return tarjetas


def secciones(pagina, estado, df, tipos, error=None, elegida=None):
    """Sections of a submenu page with their cards, form fields (options from the work table) and messages."""
    opciones = {'agrupables': columnas_agrupacion(df, tipos), 'numericas': columnas_numericas(df, tipos),
                'escala': columnas_evento(df, tipos)}
    evento = evento_vigente(estado, df, tipos)
    tarjetas = resultados(estado, df, tipos, pagina)
    elegida = elegida or {}
    lista = []
    for s in SECCIONES:
        if s['pagina'] != pagina:
            continue
        propia = elegida.get('accion') == s['accion']
        campos = [{'nombre': nombre, 'etiqueta': etiqueta, 'texto': fuente == 'orden',
                   'opciones': opciones.get(fuente, []), 'valor': elegida.get(nombre, '') if propia else ''}
                  for nombre, fuente, etiqueta in s['campos']]
        faltan = next((FALTAN_COLUMNAS[f] for _n, f, _e in s['campos'] if f in opciones and not opciones[f]), None)
        aviso = AVISO_EVENTOS if s['evento'] and evento is None else (
            f'La tabla de trabajo no tiene {faltan}.' if faltan else '')
        extra = {}
        if s['accion'] == 'acumuladas':
            extra['categorias_json'] = json.dumps({c: categorias(df[c]) for c in opciones['escala']},
                                                  ensure_ascii=False)
        lista.append({**s, **extra, 'campos': campos, 'aviso': aviso, 'tarjetas': tarjetas.get(s['accion'], []),
                      'error': error['texto'] if error and error['seccion'] == s['accion'] else ''})
    return lista


def informe(estado, df, tipos):
    """Every section with results (all pages), in page order, with the requested charts."""
    tarjetas = resultados(estado, df, tipos)
    return [{**s, 'tarjetas': tarjetas[s['accion']]} for s in SECCIONES if tarjetas.get(s['accion'])]
