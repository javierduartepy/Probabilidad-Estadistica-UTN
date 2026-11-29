"""Own functions required by the TFI (Parts 1 to 5).

Part 1 — data handling and preparation:
    inspection (Clase 2 guide, detect only): faltantes, ids_repetidos, fuera_de_rango,
    categorias_inconsistentes, inconsistencias_entre;
    detectar_codigos_especiales, detectar_fechas_centinela, tabla_calidad, preparar, validar_df_pob,
    verificar_roles, clasificar_variables.

`config` (used by preparar and friends) is a dict with:
    roles            {'X': col, 'W': col, 'G': col, 'O': col, 'B': col, 'U': col}
    b_exito          list of values (as text) of the B column that count as "success"
    o_orden          list of O categories (as text) in scale order, lowest first
    codigos_nan      list of non-response codes (as text) to turn into NaN
    duplicados       'eliminar' | 'conservar'
    w_bins           3 | 4, number of pd.cut intervals for w_grupo
    fechas           optional list of columns to convert with pd.to_datetime(dayfirst=True)
    fechas_centinela optional list of sentinel dates (as text, e.g. '01/01/4000') turned into NaT
"""
import re
import warnings

import numpy as np
import pandas as pd

ROLES = ['X', 'W', 'G', 'O', 'B', 'U']

TIPO_POR_ROL = {
    'X': 'Cuantitativa continua',
    'W': 'Cuantitativa discreta',
    'G': 'Cualitativa nominal',
    'O': 'Cualitativa ordinal',
    'B': 'Binaria (evento de interés)',
    'U': 'Cualitativa nominal (unidad de agrupamiento)',
}

# Codes commonly used for "no answer" (TFI, methodological warning 2).
CODIGOS_NUMERICOS = [-9, -1, 99, 999, 9999]
CODIGOS_TEXTO = ['NA', 'N/A', 'NAN', 'NULL', 'NONE', 'S/D', 'SD', 'SIN DATO',
                 'SIN DATOS', 'NS/NC', 'NS', 'NC', '-', '?', '']


def a_texto(serie):
    """Text form of each value; integral floats lose the '.0' (99.0 -> '99')."""
    def conv(v):
        if pd.isna(v):
            return np.nan
        if isinstance(v, (float, np.floating)) and float(v).is_integer():
            return str(int(v))
        return str(v).strip()
    return serie.map(conv)


def _mascara_codigos(serie, codigos):
    """Boolean mask of the cells whose value is one of `codigos` (compared as text)."""
    codigos = {str(c).strip().upper() for c in codigos}
    texto = a_texto(serie)
    return texto.notna() & texto.str.upper().isin(codigos)


def contar_codigos(df, columnas, codigos):
    """{column: number of cells still holding one of `codigos`} — used to verify the cleaning."""
    return {c: int(_mascara_codigos(df[c], codigos).sum()) for c in dict.fromkeys(columnas)}


def detectar_codigos_especiales(serie):
    """Return {code: count} for the usual non-response codes present in `serie`."""
    encontrados = {}
    if pd.api.types.is_numeric_dtype(serie):
        for c in CODIGOS_NUMERICOS:
            n = int((serie == c).sum())
            if n:
                encontrados[str(c)] = n
        return encontrados
    texto = a_texto(serie)
    for c in CODIGOS_TEXTO + [str(c) for c in CODIGOS_NUMERICOS]:
        n = int((texto.str.upper() == c).sum())
        if n:
            encontrados[c if c else '(vacío)'] = n
    return encontrados


# Dates outside [1900, 2200) are placeholders such as 01/01/4000 ("no end date").
ANIO_MIN_FECHA, ANIO_MAX_FECHA = 1900, 2200
_PARECE_FECHA = re.compile(r'\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4}')


def a_fecha(serie):
    """pd.to_datetime(errors='coerce', dayfirst=True) without pandas' format-inference warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        return pd.to_datetime(serie, errors='coerce', dayfirst=True)


def _fuera_de_limites(texto):
    """True when `texto` is a date pandas cannot hold (year beyond 1677-2262, e.g. 01/01/4000)."""
    if not _PARECE_FECHA.search(texto):
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            pd.to_datetime(texto, dayfirst=True)
    except pd.errors.OutOfBoundsDatetime:
        return True
    except (ValueError, TypeError, OverflowError):
        return False
    return False


def detectar_fechas_centinela(serie):
    """Return {value: count} of the dates in `serie` with year >= 2200 or < 1900. Never modifies `serie`."""
    texto = a_texto(serie)
    fechas = a_fecha(serie)
    if not pd.api.types.is_datetime64_any_dtype(fechas):  # e.g. mixed time zones
        fechas = pd.Series(pd.NaT, index=serie.index, dtype='datetime64[ns]')
    anio = fechas.dt.year
    mascara = fechas.notna() & ((anio >= ANIO_MAX_FECHA) | (anio < ANIO_MIN_FECHA))
    sin_parsear = texto.notna() & fechas.isna()
    if sin_parsear.any():
        fuera = {v for v in texto[sin_parsear].unique() if _fuera_de_limites(v)}
        mascara |= sin_parsear & texto.isin(fuera)
    return {str(v): int(n) for v, n in texto[mascara].value_counts().items()}


# --- Inspection (Clase 2 guide): these functions only detect, they never modify df ---

OPERADORES = {
    '<=': lambda a, b: a <= b,
    '<': lambda a, b: a < b,
    '>=': lambda a, b: a >= b,
    '>': lambda a, b: a > b,
    '==': lambda a, b: a == b,
    '!=': lambda a, b: a != b,
}


def _exigir_columna(df, col):
    if col not in df.columns:
        raise ValueError(f'La columna {col!r} no existe en la base.')


def faltantes(df):
    """Missing values of every column that has at least one (guide section 7)."""
    n = len(df)
    nulos = df.isna().sum()
    return [{'columna': c, 'nulos': int(v), 'pct': round(v / n * 100, 2)}
            for c, v in nulos.items() if v > 0]


def ids_repetidos(df, col):
    """Repeated identifiers (guide 8.1): n extra occurrences and every involved row."""
    _exigir_columna(df, col)
    return {'n': int(df[col].duplicated().sum()),
            'filas': df[df[col].duplicated(keep=False)].sort_values(col, kind='stable')}


def fuera_de_rango(df, col, minimo=None, maximo=None):
    """Rows whose value falls outside [minimo, maximo] (guide section 9); empty cells are not counted."""
    _exigir_columna(df, col)
    if minimo is None and maximo is None:
        raise ValueError('Indicá al menos un límite (mínimo o máximo).')
    valores = pd.to_numeric(df[col], errors='coerce')
    mascara = pd.Series(False, index=df.index)
    if minimo is not None:
        mascara |= valores < minimo
    if maximo is not None:
        mascara |= valores > maximo
    return df[mascara]


def _normalizar_texto(v):
    return ' '.join(str(v).lower().split())


def categorias_inconsistentes(serie):
    """Values that differ only in case or spaces (guide section 10)."""
    texto = serie.dropna().astype(str)
    grupos = {}
    for v in texto.unique():
        grupos.setdefault(_normalizar_texto(v), []).append(v)
    conteo = texto.value_counts()
    return [{'normalizada': k, 'variantes': sorted(vs), 'n': int(sum(conteo[v] for v in vs))}
            for k, vs in grupos.items() if len(vs) > 1]


def inconsistencias_entre(df, col_a, operador, col_b, ajuste=0):
    """Rows breaking the valid rule `col_a operador col_b + ajuste` (guide section 11).

    Example: antiguedad <= edad - 18 -> inconsistencias_entre(df, 'antiguedad', '<=', 'edad', -18).
    Rows with an empty value in either column are not counted.
    """
    _exigir_columna(df, col_a)
    _exigir_columna(df, col_b)
    if operador not in OPERADORES:
        raise ValueError(f'Operador no válido: {operador!r}.')
    a = pd.to_numeric(df[col_a], errors='coerce')
    b = pd.to_numeric(df[col_b], errors='coerce') + ajuste
    validas = a.notna() & b.notna()
    return df[validas & ~OPERADORES[operador](a, b)]


def _validar_columnas(df, roles):
    faltan = [f'{r}={roles.get(r)!r}' for r in ROLES if roles.get(r) not in df.columns]
    if faltan:
        raise ValueError('Columnas de rol inexistentes en la base: ' + ', '.join(faltan))


def tabla_calidad(df, roles):
    """Data-quality table for the six role variables (Part 1, item 2)."""
    _validar_columnas(df, roles)
    n = len(df)
    tabla = []
    for rol in ROLES:
        col = roles[rol]
        s = df[col]
        nulos = int(s.isna().sum())
        tabla.append({
            'rol': rol,
            'variable': col,
            'dtype': str(s.dtype),
            'nulos': nulos,
            'pct_nulos': round(nulos / n * 100, 2) if n else 0.0,
            'distintos': int(s.nunique(dropna=True)),
            'codigos': detectar_codigos_especiales(s),
        })
    return tabla


def _agrupar_o3(categorias):
    """Map each ordered category to one of 3 contiguous ordered groups."""
    if len(categorias) == 3:
        return {c: c for c in categorias}, list(categorias)
    mapa, etiquetas = {}, []
    for bloque in np.array_split(np.array(categorias, dtype=object), 3):
        bloque = list(bloque)
        etiqueta = bloque[0] if len(bloque) == 1 else f'{bloque[0]} – {bloque[-1]}'
        etiquetas.append(etiqueta)
        for c in bloque:
            mapa[c] = etiqueta
    return mapa, etiquetas


def preparar(df, config):
    """Apply every cleaning step and filter; return (df_pob, bitacora).

    bitacora is a list of steps: {paso, detalle, filas_antes, filas_despues, eliminadas}.
    """
    roles = config['roles']
    _validar_columnas(df, roles)
    o_orden = [str(c).strip() for c in config.get('o_orden', []) if str(c).strip()]
    if len(o_orden) < 3:
        raise ValueError('O necesita al menos 3 categorías ordenadas.')
    b_exito = [str(v).strip() for v in config.get('b_exito', [])]
    if not b_exito:
        raise ValueError('Indicá al menos un valor de la columna B que cuente como éxito.')
    fechas = list(dict.fromkeys(config.get('fechas') or []))
    for col in fechas:
        if col not in df.columns:
            raise ValueError(f'La columna de fecha {col!r} no existe en la base.')
    centinelas = {str(c).strip() for c in config.get('fechas_centinela') or [] if str(c).strip()}

    bitacora = []

    def registrar(paso, detalle, antes, despues):
        bitacora.append({'paso': paso, 'detalle': detalle, 'filas_antes': antes,
                         'filas_despues': despues, 'eliminadas': antes - despues})

    d = df.copy()
    cols = [roles[r] for r in ROLES]

    # 1. Exact duplicates
    antes = len(d)
    n_dup = int(d.duplicated().sum())
    if config.get('duplicados', 'eliminar') == 'eliminar':
        d = d.drop_duplicates()
        registrar('Duplicados exactos', f'{n_dup} filas duplicadas eliminadas.', antes, len(d))
    else:
        registrar('Duplicados exactos', f'{n_dup} filas duplicadas conservadas.', antes, len(d))

    # 2. Non-response codes -> NaN (role columns only)
    convertidos = {}
    for col in dict.fromkeys(cols):
        if not pd.api.types.is_numeric_dtype(d[col]):
            d[col] = a_texto(d[col])
            d.loc[d[col] == '', col] = np.nan
        mascara = _mascara_codigos(d[col], config.get('codigos_nan', []))
        if mascara.any():
            convertidos[col] = int(mascara.sum())
            d.loc[mascara, col] = np.nan
    detalle = ', '.join(f'{c}: {n}' for c, n in convertidos.items()) or 'ningún código encontrado'
    registrar('Códigos de no respuesta → NaN', detalle, len(d), len(d))

    # 3. Types: dates (sentinels -> NaT, then pd.to_datetime), numbers, ordered O
    if fechas:
        partes = []
        for col in fechas:
            es_centinela = a_texto(d[col]).isin(centinelas)
            d.loc[es_centinela, col] = np.nan
            validos = int(d[col].notna().sum())
            d[col] = a_fecha(d[col])
            invalidas = validos - int(d[col].notna().sum())
            partes.append(f'{col}: {int(es_centinela.sum())} fechas centinela → NaT, '
                          f'{invalidas} no interpretables → NaT')
        registrar('Columnas de fecha → datetime', '; '.join(partes), len(d), len(d))
    for rol in ('X', 'W'):
        col = roles[rol]
        nulos_antes = int(d[col].isna().sum())
        d[col] = pd.to_numeric(d[col], errors='coerce')
        nuevos = int(d[col].isna().sum()) - nulos_antes
        if nuevos:
            registrar(f'{rol} a numérico', f'{nuevos} valores no numéricos de {col} → NaN', len(d), len(d))
    col_o = roles['O']
    fuera = a_texto(d[col_o]).notna() & ~a_texto(d[col_o]).isin(o_orden)
    d[col_o] = pd.Categorical(a_texto(d[col_o]), categories=o_orden, ordered=True)
    if fuera.any():
        registrar('O a categoría ordenada', f'{int(fuera.sum())} valores de {col_o} fuera de la escala → NaN',
                  len(d), len(d))

    # 4. Drop rows without a value in any role
    for rol in ROLES:
        col = roles[rol]
        antes = len(d)
        d = d[d[col].notna()]
        if antes != len(d):
            registrar(f'Filas sin {rol}', f'Se eliminan filas con {col} vacío.', antes, len(d))
    assert len(d) > 0, 'La población quedó vacía después de los filtros: revisá roles y códigos.'

    # 5. Final types and derived variables
    if (d[roles['W']] % 1 == 0).all():
        d[roles['W']] = d[roles['W']].astype('int64')
    d[roles['G']] = a_texto(d[roles['G']]).astype('category')
    d['B'] = a_texto(d[roles['B']]).isin(b_exito).astype(bool)
    d['w_grupo'] = pd.cut(d[roles['W']], bins=int(config.get('w_bins', 3)), include_lowest=True)
    mapa, etiquetas = _agrupar_o3(o_orden)
    d['o_3'] = pd.Categorical(d[col_o].astype(str).map(mapa), categories=etiquetas, ordered=True)
    d = d.reset_index(drop=True)

    validar_df_pob(d, config)
    return d, bitacora


def validar_df_pob(df_pob, config):
    """Assertions on the prepared population (Part 1, item 4). Returns the checks that passed."""
    roles = config['roles']
    cols = [roles[r] for r in ROLES]
    chequeos = []

    assert len(df_pob) > 0, 'df_pob está vacía.'
    chequeos.append(f'df_pob tiene {len(df_pob)} filas.')
    assert not df_pob[cols].isna().any().any(), 'Hay vacíos en las variables de los roles.'
    chequeos.append('Ninguna variable de rol tiene vacíos.')
    assert np.isfinite(df_pob[roles['X']]).all(), 'X tiene valores no finitos.'
    chequeos.append('X solo tiene valores numéricos finitos.')
    assert df_pob['B'].dtype == bool, 'B no es booleana.'
    chequeos.append('B es booleana.')
    assert df_pob[roles['O']].cat.ordered, 'O no es categoría ordenada.'
    chequeos.append('O es categoría ordenada (orden de la escala).')
    assert len(df_pob['o_3'].cat.categories) == 3 and not df_pob['o_3'].isna().any(), \
        'o_3 no tiene exactamente 3 categorías sin vacíos.'
    chequeos.append('o_3 tiene 3 categorías ordenadas y sin vacíos.')
    if config.get('duplicados', 'eliminar') == 'eliminar':
        assert not df_pob.drop(columns=['B', 'w_grupo', 'o_3']).duplicated().any(), 'Quedan duplicados.'
        chequeos.append('No quedan filas duplicadas.')
    return chequeos


def verificar_roles(df_pob, config):
    """Checks of the role requirements from the TFI role table."""
    roles = config['roles']
    p = float(df_pob['B'].mean())
    n_g = int(df_pob[roles['G']].nunique())
    n_o = int(df_pob[roles['O']].nunique())
    por_u = df_pob.groupby(roles['U'], observed=True).size()
    w = df_pob[roles['W']]
    return [
        {'regla': 'Proporción de B entre 2 % y 50 %', 'valor': f'{p * 100:.2f} %', 'ok': 0.02 <= p <= 0.50},
        {'regla': 'G con 2 o 3 categorías', 'valor': str(n_g), 'ok': n_g in (2, 3)},
        {'regla': 'O con 3 o más categorías', 'valor': str(n_o), 'ok': n_o >= 3},
        {'regla': 'U agrupa varias filas por unidad',
         'valor': f'{len(por_u)} unidades; filas por unidad: mín. {por_u.min()}, '
                  f'media {por_u.mean():.1f}, máx. {por_u.max()}',
         'ok': bool(por_u.min() > 1)},
        {'regla': 'W toma solo valores enteros', 'valor': str(w.dtype), 'ok': bool((w % 1 == 0).all())},
        {'regla': 'Al menos 500 filas (sugerido)', 'valor': str(len(df_pob)), 'ok': len(df_pob) >= 500},
    ]


def _tipo_por_dtype(serie):
    if pd.api.types.is_bool_dtype(serie):
        return 'Binaria'
    if pd.api.types.is_integer_dtype(serie):
        return 'Cuantitativa discreta'
    if pd.api.types.is_float_dtype(serie):
        return 'Cuantitativa continua'
    return 'Cualitativa nominal'


def clasificar_variables(df_original, df_pob, roles):
    """Statistical type of each role vs. the dtype pandas assigned (Part 1, item 6)."""
    filas = []
    for rol in ROLES:
        col = roles[rol]
        tipo = TIPO_POR_ROL[rol]
        inferido = _tipo_por_dtype(df_original[col])
        final = df_pob['B'] if rol == 'B' else df_pob[col]
        coincide = tipo.startswith(inferido)
        if coincide:
            comentario = 'El dtype de pandas refleja el tipo estadístico.'
        elif rol == 'O':
            comentario = 'pandas no distingue escalas ordinales: se convierte a category ordenada.'
        elif rol == 'B':
            comentario = 'El evento de interés se recodifica como booleano en la columna B.'
        elif rol == 'X' and inferido == 'Cuantitativa discreta':
            comentario = 'pandas la leyó como entera; se trata como continua por su naturaleza (justificar).'
        else:
            comentario = f'pandas la interpreta como {inferido.lower()}.'
        filas.append({
            'rol': rol, 'variable': col, 'tipo_estadistico': tipo,
            'dtype_original': str(df_original[col].dtype), 'tipo_segun_pandas': inferido,
            'dtype_final': str(final.dtype), 'coincide': coincide, 'comentario': comentario,
        })
    return filas
