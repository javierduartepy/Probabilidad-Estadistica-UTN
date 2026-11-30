"""5. Variables Aleatorias Discretas y Modelos de Probabilidad over the work table of 1. Preparación (the same one
modules 2 to 4 use).

The event B ("éxito": column == value) and the seed are the ones of 3. Conteo y Probabilidad, shared with
4. Probabilidad y Teorema de Bayes: they are read from and written to module 3's state with its helpers
(validar_parte, parte_vigente, guardar_b, guardar_semilla), so A is never touched here. p = P(B) = K / N is counted
on the whole work table. This module only adds the unit column U: Y = cases with B in a unit chosen at random.
Sections (each request is kept with its option: n for the models and the simulation, the column of the small
population):
- Variable aleatoria empírica: p(y), F(y) and their checks; E(Y) and Var(Y) against the data (ddof=0).
- Binomial e hipergeométrica: Binomial(n, p) with pmf_binomial and scipy; Hipergeométrica(N, K, n) with
  scipy.stats.hypergeom(M, n, N) and the 5 % rule; a small population with n = 20 % of N and the finite population
  correction.
- Poisson y simulación: Poisson fitted to Y; Binomial(100, p) against Poisson(100 · p); simulation with
  rng = np.random.default_rng(semilla) and the closing table of models.
Every check raises ValueError with a Spanish message shown to the user.
"""
import math
import re

import numpy as np
import pandas as pd
from scipy import stats

from . import graficos
from . import unidad3_probabilidad as prob
from .unidad2_descriptiva import columnas_agrupacion

TITULO = '5. Variables Aleatorias Discretas y Modelos de Probabilidad'
AVISO_DEFINICION = f'Definí el evento B y la unidad de conteo en «{TITULO}» para calcular.'
N_DEFECTO = 10
MAX_N = 1000            # largest n of a binomial (with replacement n may exceed the rows)
N_APROXIMACION = 100    # n of the Poisson approximation
SIMULACIONES = 10_000
POBLACION_MIN, POBLACION_MAX = 50, 300   # cases of the category used as small population
MUESTRA_POBLACION = 100                  # rows of the random small population when no category fits
FRACCION_POBLACION = 0.2                 # n = round(20 % of N) in the small population
REGLA_5 = 0.05
P_POISSON = 0.05
EQUIDISPERSION = 0.2    # variance / mean within 1 ± this: equidispersion
_prob = prob._prob

# Result sections in page and report order. 'campo': None, 'n' (number of draws) or 'columna' (categorical
# column); 'grafico': text of its chart button (None: no chart).
SECCIONES = [
    {'accion': 'empirica', 'pagina': 'empirica', 'id': 'Empirica',
     'titulo': 'Función de probabilidad y de distribución de Y', 'boton': 'Calcular', 'campo': None,
     'grafico': 'Gráfico de p(y) y F(y)',
     'texto': 'Y = cantidad de casos con B en una unidad elegida al azar. Con groupby sobre la columna de unidad se '
              'cuenta Y en cada unidad; p(y) = P(Y = y) es la proporción de unidades con ese valor y F(y) = P(Y ≤ y) '
              'su acumulada.'},
    {'accion': 'esperanza', 'pagina': 'empirica', 'id': 'Esperanza',
     'titulo': 'Esperanza y varianza de Y', 'boton': 'Calcular', 'campo': None, 'grafico': None,
     'texto': 'E(Y) = Σ y · p(y) y Var(Y) = E(Y²) − [E(Y)]², calculadas desde la tabla de p(y) y comparadas con la '
              'media y la varianza (ddof=0) de Y en las unidades.'},
    {'accion': 'binomial', 'pagina': 'modelos', 'id': 'Binomial',
     'titulo': 'Modelo binomial (con reposición)', 'boton': 'Calcular', 'campo': 'n',
     'grafico': 'Gráfico de la función de probabilidad',
     'texto': 'Z = cantidad de casos con B al extraer n filas al azar con reposición, con p = P(B). La función de '
              'probabilidad se calcula con pmf_binomial (math.comb) y con scipy.stats.binom, y las probabilidades '
              'acumuladas con cdf y sf.'},
    {'accion': 'hipergeometrica', 'pagina': 'modelos', 'id': 'Hipergeometrica',
     'titulo': 'Modelo hipergeométrico (sin reposición)', 'boton': 'Calcular', 'campo': 'n',
     'grafico': 'Gráfico comparativo',
     'texto': 'Las mismas n extracciones sin reposición sobre las N filas de la tabla, con K casos con B. Se compara '
              'con la binomial y se aplica la regla del 5 % para n / N.'},
    {'accion': 'poblacion', 'pagina': 'modelos', 'id': 'PoblacionPequena',
     'titulo': 'Población pequeña', 'boton': 'Calcular', 'campo': 'columna', 'grafico': 'Gráfico comparativo',
     'texto': f'Se toma la categoría de la columna elegida con más casos entre {POBLACION_MIN} y {POBLACION_MAX} (si '
              f'no hay ninguna, una muestra aleatoria de {MUESTRA_POBLACION} filas con la semilla) y se extrae '
              'n = 20 % de N sin reposición. Se repite la comparación con la binomial y se calcula la corrección por '
              'población finita (N − n) / (N − 1).'},
    {'accion': 'poisson', 'pagina': 'poisson', 'id': 'Poisson',
     'titulo': 'Ajuste de Poisson a Y', 'boton': 'Calcular', 'campo': None, 'grafico': 'Gráfico empírica y Poisson',
     'texto': 'Poisson con λ = media de Y. Unidades observadas y esperadas (unidades · P(Y = y)) para y = 0, 1, 2 y '
              '3 o más, y comparación de la media con la varianza (equidispersión).'},
    {'accion': 'aproximacion', 'pagina': 'poisson', 'id': 'Aproximacion',
     'titulo': 'Aproximación de la binomial por Poisson', 'boton': 'Calcular', 'campo': None, 'grafico': None,
     'texto': f'n = {N_APROXIMACION} extracciones con reposición: Binomial(100, p) frente a Poisson(λ = 100 · p) en '
              'P(Z ≤ k) para tres valores de k, y verificación de las condiciones n ≥ 100 y p ≤ 0.05.'},
    {'accion': 'simulacion', 'pagina': 'poisson', 'id': 'Simulacion',
     'titulo': 'Simulación con la semilla', 'boton': 'Calcular', 'campo': 'n',
     'grafico': 'Gráfico simulación y modelos',
     'texto': f'{SIMULACIONES} muestras de n filas con reposición y {SIMULACIONES} sin reposición con '
              'rng = np.random.default_rng(semilla); frecuencias relativas simuladas frente a las funciones binomial '
              'e hipergeométrica, y cuadro final de qué modelo corresponde a cada conteo.'},
]
SECCION = {s['accion']: s for s in SECCIONES}
PAGINA_DE_ACCION = {s['accion']: s['pagina'] for s in SECCIONES}


def _verifica(ok):
    return 'se verifica' if ok else 'no se verifica'


# --- Model functions ---

def pmf_binomial(k, n, p):
    """P(Z = k) for Z ~ Binomial(n, p): C(n, k) · p^k · (1 − p)^(n − k), with math.comb."""
    return math.comb(n, k) * p ** k * (1 - p) ** (n - k)


def tres_k(lam):
    """Three k for the Poisson approximation: below, at and above λ, one √λ (at least 1) apart, never below 0."""
    centro = math.floor(lam)
    paso = max(1, round(math.sqrt(lam)))
    inicio = max(0, centro - paso)
    return [inicio, inicio + paso, inicio + 2 * paso]


# --- State and the shared definition ---

def estado_vacio():
    return {'unidad': None, 'pedidos': []}


def normalizar(estado):
    """A saved state with every key (sessions saved before a key existed)."""
    return {**estado_vacio(), **(estado or {})}


def semilla(estado3):
    return estado3.get('semilla', prob.SEMILLA_DEFECTO)


def validar_unidad(df, tipos, columna, b_columna=None):
    """The unit column U: a categorical column of the work table, other than B's, grouping several rows each."""
    columna = (columna or '').strip()
    if not columna:
        raise ValueError('Elegí la columna de la unidad de conteo.')
    if columna == b_columna:
        raise ValueError('Elegí para la unidad de conteo una columna distinta de la del evento B.')
    prob._columna(df, columna)
    if columna not in columnas_agrupacion(df, tipos):
        raise ValueError(f'«{columna}» no sirve como unidad de conteo: elegí una columna categórica cuyas '
                         'categorías agrupen varias filas.')
    if prob.etiquetas(df[columna])[0].nunique() < 2:
        raise ValueError(f'«{columna}» tiene menos de 2 categorías: no sirve como unidad de conteo.')
    return columna


def vigente(estado3, estado5, df, tipos):
    """(B, unit column): each one if it is saved and still fits the current work table, else None."""
    b = prob.parte_vigente(estado3, df, tipos, 'b')
    unidad = None
    if estado5.get('unidad'):
        try:
            unidad = validar_unidad(df, tipos, estado5['unidad'], b and b['b_columna'])
        except ValueError:
            unidad = None
    return b, unidad


def definir(estado3, estado5, df, tipos, datos):
    """Validate B, the unit column and the seed together; only when all are valid save B and the seed in module
    3's state (A kept) and the unit column in this module's state."""
    b = prob.validar_parte(df, tipos, datos, 'b')
    unidad = validar_unidad(df, tipos, datos.get('unidad'), b['b_columna'])
    prob.validar_semilla(datos.get('semilla'))
    prob.guardar_b(estado3, df, tipos, datos)
    prob.guardar_semilla(estado3, datos.get('semilla'))
    estado5['unidad'] = unidad


def _es_b(df, b):
    """True on the rows of the work table where B occurs (rows without data in B's column never do)."""
    texto = prob.etiquetas(df[b['b_columna']])[0]
    return pd.Series(df.index.isin(texto.index[texto.eq(b['b_valor'])]), index=df.index)


def _y(df, es_b, unidad):
    """(Y per unit, rows with data in the unit column): Y = cases with B in each unit."""
    grupos = prob.etiquetas(df[unidad])[0]
    return es_b.loc[grupos.index].groupby(grupos).sum().astype(int), len(grupos)


def _contexto(estado3, estado5, df, tipos):
    """Everything a calculation needs, or None while B or the unit column is missing."""
    b, unidad = vigente(estado3, estado5, df, tipos)
    if b is None or unidad is None:
        return None
    es_b = _es_b(df, b)
    n_filas, k = len(df), int(es_b.sum())
    return {'b': b, 'unidad': unidad, 'semilla': semilla(estado3), 'es_b': es_b, 'N': n_filas, 'K': k,
            'p': k / n_filas}


def contexto_definicion(estado3, estado5, df, tipos):
    """The definition card: selectors, current choice and its description."""
    columnas = prob.columnas_evento(df, tipos)
    valores = {c: prob.categorias(df[c]) for c in columnas}
    unidades = columnas_agrupacion(df, tipos)
    b, unidad = vigente(estado3, estado5, df, tipos)
    b_columna = b['b_columna'] if b else (columnas[0] if columnas else '')
    u_columna = unidad or next((c for c in unidades if c != b_columna), unidades[0] if unidades else '')
    if b and unidad:
        falta = ''
    elif b:
        falta = 'Todavía falta definir la unidad de conteo.'
    elif unidad:
        falta = 'Todavía falta definir el evento B.'
    else:
        falta = 'Todavía falta definir el evento B y la unidad de conteo.'
    p_texto = ''
    if b:
        k = int(_es_b(df, b).sum())
        p_texto = f'P(B) = {k} / {len(df)} = {_prob(k / len(df))}'
    unidad_texto = ''
    if unidad:
        unidad_texto = f'Unidad de conteo: «{unidad}» ({prob.etiquetas(df[unidad])[0].nunique()} unidades)'
    return {'def_columnas': columnas, 'def_categorias': valores, 'def_unidades': unidades, 'def_falta': falta,
            'def_b_texto': prob.describir_parte(b, 'b') if b else '', 'def_p_texto': p_texto,
            'def_unidad_texto': unidad_texto, 'def_semilla_texto': f'Semilla: {semilla(estado3)}',
            'def_sel': {'b_columna': b_columna, 'b_valores': valores.get(b_columna, []),
                        'b_valor': b['b_valor'] if b else '', 'unidad': u_columna, 'semilla': semilla(estado3)}}


# --- Variable aleatoria empírica ---

def calcular_empirica(df, _tipos, ctx, _opcion):
    unidad = ctx['unidad']
    y, filas = _y(df, ctx['es_b'], unidad)
    pmf = y.value_counts(normalize=True).sort_index()
    conteo = y.value_counts().sort_index()
    acumulada = pmf.cumsum()
    suma = float(pmf.sum())
    tabla = [[int(v), int(conteo[v]), _prob(pmf[v]), _prob(acumulada[v])] for v in pmf.index]
    valores = [int(v) for v in pmf.index]
    return {'titulo': f'Y = casos con B por «{unidad}»', 'bloques': [
        prob._bloque('', [f'{prob.describir_parte(ctx["b"], "b")} · unidad de conteo: «{unidad}» · {len(y)} unidades '
                          f'con {filas} filas · filas sin dato en «{unidad}»: {len(df) - filas} (excluidas)']),
        prob._bloque('Función de probabilidad y de distribución', [],
                     prob._tabla(['y', 'Unidades', 'p(y) = P(Y = y)', 'F(y) = P(Y ≤ y)'], tabla)),
        prob._bloque('Verificación', [f'p(y) ≥ 0 para cada y → {_verifica(bool((pmf >= 0).all()))}',
                                      f'Σ p(y) = {_prob(suma)} → {_verifica(math.isclose(suma, 1))}']),
        prob._bloque('Probabilidades', [
            f'P(Y = 0) = {_prob(float(pmf.get(0, 0.0)))}',
            f'P(Y ≤ 1) = F(1) = {_prob(float(pmf[pmf.index <= 1].sum()))}',
            f'P(Y ≥ 1) = 1 − P(Y = 0) = {_prob(float(pmf[pmf.index >= 1].sum()))}',
            f'P(Y > 1) = 1 − F(1) = {_prob(float(pmf[pmf.index > 1].sum()))}'])],
        'dibujar': lambda: graficos.bastones_y_acumulada(valores, pmf.tolist(), acumulada.tolist(),
                                                         f'Y = casos con B por {unidad}', 'y')}


def calcular_esperanza(df, _tipos, ctx, _opcion):
    unidad = ctx['unidad']
    y, _filas = _y(df, ctx['es_b'], unidad)
    pmf = y.value_counts(normalize=True).sort_index()
    valores = pmf.index.to_numpy()
    esperanza = float((valores * pmf).sum())
    e2 = float((valores ** 2 * pmf).sum())
    var = e2 - esperanza ** 2
    media, varianza = float(y.mean()), float(y.var(ddof=0))
    tabla = [[int(v), _prob(pmf[v]), _prob(v * pmf[v]), _prob(v ** 2 * pmf[v])] for v in pmf.index]
    tabla.append(['Total', _prob(float(pmf.sum())), _prob(esperanza), _prob(e2)])
    coincide = lambda a, b: 'coincide' if math.isclose(a, b, abs_tol=1e-9) else 'no coincide'  # noqa: E731
    return {'titulo': f'E(Y) y Var(Y) con unidad «{unidad}»', 'bloques': [
        prob._bloque('', [], prob._tabla(['y', 'p(y)', 'y · p(y)', 'y² · p(y)'], tabla)),
        prob._bloque('Esperanza y varianza', [
            f'E(Y) = Σ y · p(y) = {_prob(esperanza)}', f'E(Y²) = Σ y² · p(y) = {_prob(e2)}',
            f'Var(Y) = E(Y²) − [E(Y)]² = {_prob(e2)} − {_prob(esperanza)}² = {_prob(var)}',
            f'Desvío estándar σ(Y) = √Var(Y) = {_prob(math.sqrt(max(var, 0.0)))}']),
        prob._bloque('Comparación con los datos', [
            f'Media de Y en las {len(y)} unidades: {_prob(media)} → {coincide(media, esperanza)} con E(Y)',
            f'Varianza de Y en las unidades (ddof=0): {_prob(varianza)} → {coincide(varianza, var)} con Var(Y)'])]}


# --- Binomial e hipergeométrica ---

def _forma(p):
    if p == 0:
        return 'p = 0.0000: Z vale 0 en todas las extracciones (B no ocurre en la tabla).'
    if p == 1:
        return 'p = 1.0000: Z vale n en todas las extracciones (B ocurre en todas las filas).'
    if p < 0.5:
        return (f'p = {_prob(p)} < 0.5: asimetría positiva, la probabilidad se concentra en valores bajos de k y la '
                'cola se extiende hacia la derecha.')
    if p > 0.5:
        return (f'p = {_prob(p)} > 0.5: asimetría negativa, la probabilidad se concentra en valores altos de k y la '
                'cola se extiende hacia la izquierda.')
    return 'p = 0.5000: distribución simétrica alrededor de n / 2.'


def calcular_binomial(_df, _tipos, ctx, opcion):
    n, p, k_b, n_filas = int(opcion), ctx['p'], ctx['K'], ctx['N']
    propias = [pmf_binomial(k, n, p) for k in range(n + 1)]
    de_scipy = stats.binom.pmf(np.arange(n + 1), n, p)
    iguales = [math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-15) for a, b in zip(propias, de_scipy)]
    tabla = [[k, _prob(propias[k]), _prob(de_scipy[k]), 'sí' if iguales[k] else 'no'] for k in range(n + 1)]
    var = n * p * (1 - p)
    return {'titulo': f'Binomial(n = {n}, p = {_prob(p)})', 'bloques': [
        prob._bloque('Condiciones del modelo', [
            'Ensayos de Bernoulli: cada extracción da B (éxito) o no B (fracaso).',
            'Independencia: las extracciones son con reposición, el resultado de una no cambia las demás.',
            f'p constante: en cada extracción P(B) = K / N = {k_b} / {n_filas} = {_prob(p)}.']),
        prob._bloque('Función de probabilidad',
                     [f'pmf_binomial y scipy.stats.binom.pmf coinciden para k = 0 … {n} → {_verifica(all(iguales))}'],
                     prob._tabla(['k', 'pmf_binomial(k, n, p)', 'scipy.stats.binom.pmf', 'Coinciden'], tabla)),
        prob._bloque('Probabilidades', [
            f'P(Z = 0) = {_prob(stats.binom.pmf(0, n, p))}', f'P(Z = 1) = {_prob(stats.binom.pmf(1, n, p))}',
            f'P(Z ≤ 2) = binom.cdf(2, n, p) = {_prob(stats.binom.cdf(2, n, p))}',
            f'P(Z ≥ 1) = binom.sf(0, n, p) = {_prob(stats.binom.sf(0, n, p))}']),
        prob._bloque('Esperanza y varianza', [
            f'E(Z) = n · p = {n} · {_prob(p)} = {_prob(n * p)}', f'Var(Z) = n · p · (1 − p) = {_prob(var)}',
            f'Desvío estándar = {_prob(math.sqrt(var))}']),
        prob._bloque('Forma', [_forma(p)])],
        'dibujar': lambda: graficos.bastones(list(range(n + 1)), list(de_scipy),
                                             f'Binomial(n = {n}, p = {p:.4f})', 'k')}


def _regla_5(n, n_filas):
    fraccion = n / n_filas
    if fraccion <= REGLA_5:
        lectura = ('n / N ≤ 5 %: la binomial es una buena aproximación de la hipergeométrica (extraer sin reposición '
                   'casi no cambia la proporción de B).')
    else:
        lectura = ('n / N > 5 %: la binomial no es una buena aproximación; conviene usar la hipergeométrica, que '
                   'tiene menor varianza.')
    return [f'n / N = {n} / {n_filas} = {prob._pct(n / n_filas * 100)}', lectura]


def _comparacion(n_filas, k_b, n, titulo):
    """Blocks comparing Binomial(n, K / N) with Hipergeométrica(N, K, n), and its chart."""
    p = k_b / n_filas
    hiper = stats.hypergeom(n_filas, k_b, n)
    ks = np.arange(n + 1)
    binomial, hipergeometrica = stats.binom.pmf(ks, n, p), hiper.pmf(ks)
    diferencias = np.abs(binomial - hipergeometrica)
    fpc = (n_filas - n) / (n_filas - 1) if n_filas > 1 else 0.0
    tabla = [[k, _prob(binomial[k]), _prob(hipergeometrica[k]), _prob(diferencias[k])] for k in range(n + 1)]
    bloques = [
        prob._bloque('Binomial frente a hipergeométrica', [f'Diferencia máxima: {_prob(float(diferencias.max()))}'],
                     prob._tabla(['k', 'Binomial(n, p)', 'Hipergeométrica', 'Diferencia'], tabla)),
        prob._bloque('Esperanza y varianza', [
            f'E(Z) = n · K / N = {_prob(n * k_b / n_filas)} en los dos modelos',
            f'Var binomial = n · p · (1 − p) = {_prob(n * p * (1 - p))}',
            f'Var hipergeométrica = n · p · (1 − p) · (N − n) / (N − 1) = {_prob(float(hiper.var()))}',
            f'Corrección por población finita (N − n) / (N − 1) = ({n_filas} − {n}) / ({n_filas} − 1) = '
            f'{_prob(fpc)}']),
        prob._bloque('Regla del 5 %', _regla_5(n, n_filas))]
    dibujar = lambda: graficos.comparar_probabilidades(  # noqa: E731
        [str(k) for k in ks], {'Binomial': binomial.tolist(), 'Hipergeométrica': hipergeometrica.tolist()},
        titulo, 'k')
    return bloques, fpc, dibujar


def calcular_hipergeometrica(_df, _tipos, ctx, opcion):
    n, n_filas, k_b = int(opcion), ctx['N'], ctx['K']
    bloques, _fpc, dibujar = _comparacion(n_filas, k_b, n, f'Binomial e hipergeométrica con n = {n}')
    return {'titulo': f'Hipergeométrica(N = {n_filas}, K = {k_b}, n = {n})', 'bloques': [
        prob._bloque('', [
            'Extracciones sin reposición: cada fila puede salir una sola vez y la proporción de B cambia de una '
            'extracción a otra.',
            f'scipy.stats.hypergeom(M, n, N) usa el orden población, éxitos, extracciones: M = N = {n_filas} filas, '
            f'n = K = {k_b} casos con B, N = n = {n} extracciones.'])] + bloques,
        'dibujar': dibujar}


def _poblacion_pequena(df, tipos, ctx, columna):
    """(title, selection line, rows): the category of 'columna' with most cases between POBLACION_MIN and
    POBLACION_MAX (alphabetical first on a tie) or, when none fits, MUESTRA_POBLACION random rows with the seed."""
    grupos = prob._categorica(df, columna, tipos)
    conteo = grupos.value_counts()
    en_rango = conteo[(conteo >= POBLACION_MIN) & (conteo <= POBLACION_MAX)].sort_index()
    if len(en_rango):
        categoria = en_rango.idxmax()
        filas = grupos.index[grupos == categoria]
        return (f'Población pequeña: «{columna}» = «{categoria}»',
                f'Categoría «{categoria}» de «{columna}»: {len(filas)} casos (entre {POBLACION_MIN} y '
                f'{POBLACION_MAX}).', filas)
    rng = np.random.default_rng(ctx['semilla'])
    m = min(MUESTRA_POBLACION, len(df))
    filas = rng.choice(df.index.to_numpy(), size=m, replace=False)
    return (f'Población pequeña: muestra aleatoria de {m} filas',
            f'Ninguna categoría de «{columna}» tiene entre {POBLACION_MIN} y {POBLACION_MAX} casos: se usa una muestra '
            f'aleatoria de {m} filas de la tabla de trabajo con rng = np.random.default_rng({ctx["semilla"]}).', filas)


def calcular_poblacion(df, tipos, ctx, opcion):
    titulo, seleccion, filas = _poblacion_pequena(df, tipos, ctx, opcion)
    n_filas = len(filas)
    k_b = int(ctx['es_b'].loc[filas].sum())
    n = round(FRACCION_POBLACION * n_filas)
    if n < 1:
        raise ValueError('La población pequeña tiene muy pocas filas para extraer el 20 %.')
    bloques, fpc, dibujar = _comparacion(n_filas, k_b, n, f'Población pequeña: N = {n_filas}, n = {n}')
    fraccion = prob._pct(n / n_filas * 100)
    return {'titulo': titulo, 'bloques': [
        prob._bloque('', [seleccion, f'N = {n_filas} filas · K = {k_b} casos con B · p = K / N = '
                                     f'{_prob(k_b / n_filas)} · n = round(20 % de N) = {n} extracciones sin reposición'])]
        + bloques + [prob._bloque('Cuándo deja de servir la binomial', [
            'La binomial supone p constante en cada extracción. Sin reposición, cada fila extraída cambia la '
            'proporción de B que queda: con n / N chico el cambio es despreciable, pero cuando n / N supera el 5 % la '
            'binomial sobrestima la varianza y deja de ser una buena aproximación.',
            f'En esta población n / N = {fraccion}: la varianza real es la binomial multiplicada por {_prob(fpc)}.'])],
        'dibujar': dibujar}


# --- Poisson y simulación ---

def _dispersion(y):
    """(variance / mean, reading, conclusion) of Y; mean 0 raises."""
    media, varianza = float(y.mean()), float(y.var(ddof=0))
    if media == 0:
        raise ValueError('Y vale 0 en todas las unidades: no se puede ajustar Poisson (λ = 0).')
    d = varianza / media
    if abs(d - 1) <= EQUIDISPERSION:
        return d, ('Equidispersión aproximada: la varianza es parecida a la media, como exige Poisson.',
                   'El modelo de Poisson es razonable para Y: los supuestos de casos independientes con tasa '
                   'constante por unidad no se contradicen con los datos.')
    if d < 1:
        return d, ('Subdispersión: la varianza es menor que la media.',
                   'El modelo de Poisson no es razonable para Y. Falla el supuesto de conteo sin tope: cada unidad '
                   'tiene una cantidad limitada de filas, así que Y no puede crecer sin límite y varía menos de lo que '
                   'predice Poisson.')
    return d, ('Sobredispersión: la varianza es mayor que la media.',
               'El modelo de Poisson no es razonable para Y. Falla el supuesto de tasa constante: las unidades '
               'difieren en tamaño o en proporción de B, y los casos no ocurren con la misma intensidad en todas.')


def calcular_poisson(df, _tipos, ctx, _opcion):
    unidad = ctx['unidad']
    y, _filas = _y(df, ctx['es_b'], unidad)
    d, (lectura, conclusion) = _dispersion(y)
    lam, u = float(y.mean()), len(y)
    probabilidades = [float(stats.poisson.pmf(v, lam)) for v in (0, 1, 2)] + [float(stats.poisson.sf(2, lam))]
    observadas = [int((y == v).sum()) for v in (0, 1, 2)] + [int((y >= 3).sum())]
    etiquetas = ['0', '1', '2', '3 o más']
    tabla = [[v if i < 3 else etiquetas[i], observadas[i], _prob(probabilidades[i]), _prob(u * probabilidades[i])]
             for i, v in enumerate((0, 1, 2, 3))]
    tabla.append(['Total', u, _prob(sum(probabilidades)), _prob(u * sum(probabilidades))])
    return {'titulo': f'Poisson(λ = {_prob(lam)}) para Y por «{unidad}»', 'bloques': [
        prob._bloque('', [f'λ = media de Y en las {u} unidades = {_prob(lam)}'],
                     prob._tabla(['y', 'Unidades observadas', 'P(Y = y) Poisson', 'Unidades esperadas'], tabla)),
        prob._bloque('Media y varianza', [
            f'Media de Y = {_prob(lam)} · Varianza de Y (ddof=0) = {_prob(float(y.var(ddof=0)))} · '
            f'Varianza / media = {_prob(d)}', lectura]),
        prob._bloque('Conclusión', [conclusion])],
        'dibujar': lambda: graficos.comparar_probabilidades(
            etiquetas, {'Empírica': [o / u for o in observadas], 'Poisson': probabilidades},
            f'Y por {unidad}: empírica y Poisson(λ = {lam:.4f})', 'y')}


def calcular_aproximacion(_df, _tipos, ctx, _opcion):
    n, p = N_APROXIMACION, ctx['p']
    lam = n * p
    filas, diferencias = [], []
    for k in tres_k(lam):
        b, q = float(stats.binom.cdf(k, n, p)), float(stats.poisson.cdf(k, lam))
        diferencias.append(abs(b - q))
        filas.append([k, _prob(b), _prob(q), _prob(abs(b - q))])
    p_chico = p <= P_POISSON
    if p_chico:
        conclusion = 'Se cumplen las dos condiciones: Poisson(λ = n · p) aproxima bien a la binomial.'
    else:
        conclusion = (f'No se cumplen las dos condiciones: con p > 0.05 la varianza binomial n · p · (1 − p) = '
                      f'{_prob(n * p * (1 - p))} queda por debajo de la de Poisson (λ = {_prob(lam)}) y la '
                      f'aproximación pierde precisión (diferencia máxima {_prob(max(diferencias))}). Conviene usar la '
                      'binomial exacta.')
    return {'titulo': f'Binomial(100, {_prob(p)}) y Poisson(λ = {_prob(lam)})', 'bloques': [
        prob._bloque('', [f'n = 100 · p = {_prob(p)} · λ = n · p = {_prob(lam)}'],
                     prob._tabla(['k', 'Binomial(100, p): P(Z ≤ k)', 'Poisson(λ): P(Z ≤ k)', 'Diferencia'], filas)),
        prob._bloque('Condiciones', [
            'n = 100 ≥ 100 → se cumple',
            f'p = {_prob(p)} ≤ 0.05 → se cumple' if p_chico else f'p = {_prob(p)} > 0.05 → no se cumple',
            conclusion])]}


def _modelos_por_conteo(df, ctx, n):
    """Closing table: which model fits each count worked in the module and why."""
    n_filas, k_b, p = ctx['N'], ctx['K'], ctx['p']
    y, _filas = _y(df, ctx['es_b'], ctx['unidad'])
    try:
        d, _textos = _dispersion(y)
    except ValueError:
        fila_y = ['Distribución empírica de Y', 'Y vale 0 en todas las unidades.']
    else:
        if abs(d - 1) <= EQUIDISPERSION:
            fila_y = ['Poisson(λ = media de Y)', f'Varianza / media = {_prob(d)}, cerca de 1.']
        else:
            fila_y = ['Distribución empírica de Y',
                      f'Varianza / media = {_prob(d)}: {"sub" if d < 1 else "sobre"}dispersión, Poisson no ajusta.']
    fraccion = n / n_filas
    regla = (f'Es el modelo exacto; n / N = {prob._pct(fraccion * 100)} ≤ 5 %: la binomial es una buena aproximación.'
             if fraccion <= REGLA_5 else
             f'Es el modelo exacto; n / N = {prob._pct(fraccion * 100)} > 5 %: la binomial no es una buena '
             'aproximación.')
    if p <= P_POISSON:
        fila_100 = ['Poisson(λ = 100 · p)', f'p = {_prob(p)} ≤ 0.05: la aproximación de Poisson es precisa.']
    else:
        fila_100 = ['Binomial(100, p)', f'p = {_prob(p)} > 0.05: la aproximación de Poisson no es precisa.']
    return prob._tabla(['Conteo', 'Modelo', 'Por qué'], [
        ['Y: casos con B por unidad', *fila_y],
        [f'Z con reposición, n = {n}', f'Binomial(n = {n}, p = {_prob(p)})',
         'Extracciones independientes con la misma p = P(B) en cada una.'],
        [f'Z sin reposición, n = {n}', f'Hipergeométrica(N = {n_filas}, K = {k_b}, n = {n})', regla],
        ['Población pequeña, n = 20 % de N', 'Hipergeométrica',
         'n / N = 20 % > 5 %: la binomial sobrestima la varianza; hay que aplicar la corrección (N − n) / (N − 1).'],
        ['Z con n = 100', *fila_100]])


def calcular_simulacion(df, _tipos, ctx, opcion):
    n, n_filas, k_b, p, semilla_ = int(opcion), ctx['N'], ctx['K'], ctx['p'], ctx['semilla']
    marcas = ctx['es_b'].to_numpy()
    rng = np.random.default_rng(semilla_)
    con = marcas[rng.integers(0, n_filas, size=(SIMULACIONES, n))].sum(axis=1)
    sin = np.array([marcas[rng.choice(n_filas, size=n, replace=False)].sum() for _ in range(SIMULACIONES)])
    hiper = stats.hypergeom(n_filas, k_b, n)
    ks = np.arange(n + 1)
    f_con = [float((con == k).mean()) for k in ks]
    f_sin = [float((sin == k).mean()) for k in ks]
    binomial, hipergeometrica = stats.binom.pmf(ks, n, p), hiper.pmf(ks)
    tabla = [[k, _prob(f_con[k]), _prob(binomial[k]), _prob(f_sin[k]), _prob(hipergeometrica[k])] for k in ks]
    momentos = [['Con reposición', _prob(float(con.mean())), _prob(n * p), _prob(float(con.var())),
                 _prob(n * p * (1 - p))],
                ['Sin reposición', _prob(float(sin.mean())), _prob(n * k_b / n_filas), _prob(float(sin.var())),
                 _prob(float(hiper.var()))]]
    return {'titulo': f'{SIMULACIONES} muestras de n = {n} con semilla {semilla_}', 'bloques': [
        prob._bloque('', [f'Semilla: {semilla_} · rng = np.random.default_rng({semilla_})',
                          f'{SIMULACIONES} muestras de n = {n} filas con reposición y {SIMULACIONES} sin reposición '
                          f'sobre las N = {n_filas} filas · p = {_prob(p)}']),
        prob._bloque('Frecuencias simuladas y modelos', [],
                     prob._tabla(['k', 'Simulada con reposición', 'Binomial', 'Simulada sin reposición',
                                  'Hipergeométrica'], tabla)),
        prob._bloque('Media y varianza', [],
                     prob._tabla(['Conteo', 'Media simulada', 'Media teórica', 'Varianza simulada (ddof=0)',
                                  'Varianza teórica'], momentos)),
        prob._bloque('Qué modelo corresponde a cada conteo', [], _modelos_por_conteo(df, ctx, n))],
        'dibujar': lambda: graficos.comparar_probabilidades(
            [str(k) for k in ks], {'Simulada con reposición': f_con, 'Binomial': binomial.tolist(),
                                   'Simulada sin reposición': f_sin, 'Hipergeométrica': hipergeometrica.tolist()},
            f'Simulación con semilla {semilla_} y modelos (n = {n})', 'k')}


CALCULOS = {'empirica': calcular_empirica, 'esperanza': calcular_esperanza, 'binomial': calcular_binomial,
            'hipergeometrica': calcular_hipergeometrica, 'poblacion': calcular_poblacion,
            'poisson': calcular_poisson, 'aproximacion': calcular_aproximacion, 'simulacion': calcular_simulacion}


# --- Saved requests ---

def validar_n(texto, maximo):
    t = str(texto if texto is not None else '').strip()
    if not re.fullmatch(r'\d+', t) or not 1 <= int(t) <= maximo:
        raise ValueError(f'n debe ser un número entero entre 1 y {maximo}.')
    return int(t)


def _columnas_poblacion(df, tipos, ctx):
    return [c for c in columnas_agrupacion(df, tipos) if c != ctx['b']['b_columna']]


def _opcion(accion, texto, df, tipos, ctx):
    """The request's option, validated and normalized: '' (no field), n as text or the small population column."""
    campo = SECCION[accion]['campo']
    if campo == 'n':
        return str(validar_n(texto, MAX_N if accion == 'binomial' else ctx['N']))
    if campo == 'columna':
        columna = (texto or '').strip()
        if not columna:
            raise ValueError('Elegí la columna de la población pequeña.')
        if columna == ctx['b']['b_columna']:
            raise ValueError('Elegí para la población pequeña una columna distinta de la del evento B.')
        prob._categorica(df, columna, tipos)
        return columna
    return ''


def _buscar(estado5, accion, opcion):
    return next((p for p in estado5['pedidos'] if (p['accion'], p.get('opcion', '')) == (accion, opcion)), None)


def registrar(estado3, estado5, df, tipos, datos):
    """Validate one request (any dict-like: the POST) and apply it to the saved states; ValueError otherwise."""
    accion = datos.get('accion', '')
    if accion == 'definir':
        definir(estado3, estado5, df, tipos, datos)
    elif accion in CALCULOS:
        ctx = _contexto(estado3, estado5, df, tipos)
        if ctx is None:
            raise ValueError(AVISO_DEFINICION)
        opcion = _opcion(accion, datos.get('opcion'), df, tipos, ctx)
        CALCULOS[accion](df, tipos, ctx, opcion)
        if _buscar(estado5, accion, opcion) is None:
            estado5['pedidos'].append({'accion': accion, 'opcion': opcion, 'grafico': False})
    elif accion in ('quitar', 'grafico'):
        objetivo = datos.get('objetivo', '')
        pedido = _buscar(estado5, objetivo, datos.get('opcion', '') or '')
        if pedido is None:
            raise ValueError('No hay un resultado para limpiar.' if accion == 'quitar'
                             else 'Primero calculá el resultado.')
        if accion == 'quitar':
            estado5['pedidos'].remove(pedido)
        elif not SECCION[objetivo]['grafico']:
            raise ValueError('Este resultado no tiene gráfico.')
        else:
            pedido['grafico'] = True
    else:
        raise ValueError('Acción desconocida.')


def seccion_de(datos):
    """Section where a request's error is shown ('definicion' for the definition card)."""
    accion = datos.get('accion', '')
    if accion == 'definir':
        return 'definicion'
    return datos.get('objetivo', '') if accion in ('quitar', 'grafico') else accion


def resultados(estado3, estado5, df, tipos, pagina=None):
    """{action: [card]} recalculated on the current table; a requested chart is drawn; requests that no longer
    fit (definition missing, n above the rows, column gone) are skipped."""
    ctx = _contexto(estado3, estado5, df, tipos)
    if ctx is None:
        return {}
    tarjetas = {}
    for p in estado5.get('pedidos', []):
        if p.get('accion') not in CALCULOS or (pagina and PAGINA_DE_ACCION[p['accion']] != pagina):
            continue
        try:
            opcion = _opcion(p['accion'], p.get('opcion', ''), df, tipos, ctx)
            datos = CALCULOS[p['accion']](df, tipos, ctx, opcion)
        except ValueError:
            continue
        dibujar = datos.pop('dibujar', None)
        datos.update(p, imagen=dibujar() if p.get('grafico') and dibujar else None)
        tarjetas.setdefault(p['accion'], []).append(datos)
    return tarjetas


def secciones(pagina, estado3, estado5, df, tipos, error=None, elegida=None):
    """Sections of a submenu page with their cards, form field and messages."""
    ctx = _contexto(estado3, estado5, df, tipos)
    tarjetas = resultados(estado3, estado5, df, tipos, pagina)
    elegida = elegida or {}
    lista = []
    for s in SECCIONES:
        if s['pagina'] != pagina:
            continue
        propia = elegida.get('accion') == s['accion']
        campos, aviso = [], ''
        if s['campo'] == 'n':
            campos = [{'tipo': 'numero', 'etiqueta': 'n (extracciones)',
                       'valor': elegida.get('opcion', '') if propia else str(N_DEFECTO)}]
        elif s['campo'] == 'columna':
            opciones = _columnas_poblacion(df, tipos, ctx) if ctx else []
            campos = [{'tipo': 'columna', 'etiqueta': 'Columna categórica', 'opciones': opciones,
                       'valor': elegida.get('opcion', '') if propia else ''}]
            if ctx and not opciones:
                aviso = 'La tabla de trabajo no tiene columnas categóricas distintas de la del evento B.'
        lista.append({**s, 'campos': campos, 'aviso_definicion': AVISO_DEFINICION if ctx is None else '', 'aviso': aviso,
                      'tarjetas': tarjetas.get(s['accion'], []),
                      'error': error['texto'] if error and error['seccion'] == s['accion'] else ''})
    return lista


def informe(estado3, estado5, df, tipos):
    """Every section with results (all pages), in page order, with the requested charts."""
    tarjetas = resultados(estado3, estado5, df, tipos)
    return [{**s, 'tarjetas': tarjetas[s['accion']]} for s in SECCIONES if tarjetas.get(s['accion'])]
