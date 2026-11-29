"""Module 1 — Preparación (TFI Part 1: data handling and preparation)."""
import os

import pandas as pd
from django.conf import settings

import funciones as fn

DATOS_DIR = os.path.join(settings.BASE_DIR, 'datos')
MAX_VALORES_FORM = 60


def nombre_export(dataset):
    return os.path.splitext(os.path.basename(dataset))[0] + '_df_pob.csv'


def config_desde_post(post, columnas=None):
    """Build the preparar() config from the role form.

    `columnas`: names the form offers for the date picker; when given, other names are dropped
    (procesar_modulo1 applies the same filter against the file's columns).
    """
    fechas = [c for c in dict.fromkeys(post.getlist('fechas')) if c]
    if columnas is not None:
        fechas = [c for c in fechas if c in columnas]
    try:
        w_bins = int(post.get('w_bins', 3))
    except ValueError:
        w_bins = 3
    return {
        'roles': {r: post.get(f'rol_{r}', '') for r in fn.ROLES},
        'b_exito': [v.strip() for v in post.getlist('b_exito') if v.strip()],
        'o_orden': [v.strip() for v in post.get('o_orden', '').splitlines() if v.strip()],
        'codigos_nan': [c.strip() for c in post.get('codigos_nan', '').split(',') if c.strip()],
        'duplicados': 'conservar' if post.get('duplicados') == 'conservar' else 'eliminar',
        'w_bins': w_bins if w_bins in (3, 4) else 3,
        'unidad_analisis': post.get('unidad_analisis', '').strip(),
        'fechas': fechas,
        'fechas_centinela': [c.strip() for c in post.get('fechas_centinela', '').split(',') if c.strip()],
    }


def _fechas_centinela(df):
    """[{columna, valores: {value: count}}] of the non-numeric columns holding sentinel dates."""
    encontradas = []
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            continue
        valores = fn.detectar_fechas_centinela(df[c])
        if valores:
            encontradas.append({'columna': c, 'valores': valores})
    return encontradas


def _fechas_sugeridas(df):
    sugeridas = []
    for f in _fechas_centinela(df):
        sugeridas += [v for v in f['valores'] if v not in sugeridas]
    return sugeridas


def _inspeccion(df, meta):
    return {
        'filas': len(df),
        'columnas': df.shape[1],
        'lectura': meta,
        'dtypes': [{'columna': c, 'dtype': str(t), 'nulos': int(df[c].isna().sum()),
                    'distintos': int(df[c].nunique(dropna=True))} for c, t in df.dtypes.items()],
        'head': df.head(5).to_html(classes='table table-sm table-striped mb-0', index=False, border=0),
        'duplicados': int(df.duplicated().sum()),
    }


def _valores_por_columna(df):
    """Distinct values (as text) of each low-cardinality column, for the B and O pickers."""
    valores = {}
    for c in df.columns:
        if df[c].nunique(dropna=True) <= MAX_VALORES_FORM:
            unicos = fn.a_texto(df[c]).dropna().unique().tolist()
            valores[c] = sorted(unicos, key=lambda v: (_num(v) is None, _num(v), v))
    return valores


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _codigos_sugeridos(df):
    sugeridos = []
    for c in df.columns:
        for codigo in fn.detectar_codigos_especiales(df[c]):
            if codigo != '(vacío)' and codigo not in sugeridos:
                sugeridos.append(codigo)
    return sugeridos


def _derivadas(df_pob, config):
    roles = config['roles']
    w = df_pob['w_grupo'].value_counts(sort=False)
    o3 = df_pob.groupby('o_3', observed=False)[roles['O']].agg(
        lambda s: ', '.join(str(c) for c in s.cat.remove_unused_categories().cat.categories))
    n_o3 = df_pob['o_3'].value_counts(sort=False)
    return {
        'w_grupo': [{'intervalo': str(i), 'n': int(n)} for i, n in w.items()],
        'o_3': [{'categoria': str(c), 'incluye': o3.get(c, ''), 'n': int(n_o3.get(c, 0))} for c in n_o3.index],
    }


def procesar_modulo1(df, meta, dataset, config=None, exportar=False):
    """Build the template context; run preparar() and optionally export df_pob."""
    if config and 'fechas' in config:
        # only the columns the date picker offers (the file's columns) reach preparar
        config = dict(config, fechas=[c for c in config['fechas'] if c in df.columns])
    ctx = {
        'inspeccion': _inspeccion(df, meta),
        'columnas': list(df.columns),
        'valores_por_columna': _valores_por_columna(df),
        'codigos_sugeridos': ', '.join(_codigos_sugeridos(df)),
        'fechas_sugeridas': ', '.join(_fechas_sugeridas(df)),
        'roles_def': [{'rol': r, 'tipo': fn.TIPO_POR_ROL[r],
                       'seleccion': (config or {}).get('roles', {}).get(r, '')} for r in fn.ROLES],
        'config': config,
        'form': {
            'b_exito': (config or {}).get('b_exito', []),
            'o_orden': '\n'.join((config or {}).get('o_orden', [])),
            'codigos_nan': ', '.join(config['codigos_nan']) if config else None,
            'duplicados': (config or {}).get('duplicados', 'eliminar'),
            'w_bins': (config or {}).get('w_bins', 3),
            'unidad_analisis': (config or {}).get('unidad_analisis', ''),
            'fechas': (config or {}).get('fechas', []),
            'fechas_centinela': (', '.join(config['fechas_centinela'])
                                 if config and 'fechas_centinela' in config else None),
        },
    }
    if not config:
        return ctx

    try:
        ctx['calidad'] = fn.tabla_calidad(df, config['roles'])
        df_pob, bitacora = fn.preparar(df, config)
    except (ValueError, AssertionError) as exc:
        ctx['error'] = str(exc)
        return ctx

    cols_roles = [config['roles'][r] for r in fn.ROLES]
    cols_tipos = cols_roles + ['B', 'w_grupo', 'o_3']
    cols_tipos += [c for c in config.get('fechas', []) if c not in cols_tipos]
    es_limpieza = ('Códigos', 'a numérico', 'O a categoría', 'fecha')
    ctx.update({
        'bitacora': bitacora,
        'bitacora_limpieza': [p for p in bitacora if any(k in p['paso'] for k in es_limpieza)],
        'bitacora_filtros': [p for p in bitacora if not any(k in p['paso'] for k in es_limpieza)],
        'codigos_restantes': [{'columna': c, 'n': n} for c, n in
                              fn.contar_codigos(df_pob, cols_roles, config['codigos_nan']).items()],
        'n_inicial': len(df),
        'n_final': len(df_pob),
        'asserts': fn.validar_df_pob(df_pob, config),
        'verificacion': fn.verificar_roles(df_pob, config),
        'clasificacion': fn.clasificar_variables(df, df_pob, config['roles']),
        'derivadas': _derivadas(df_pob, config),
        'tipos_finales': [{'columna': c, 'dtype': str(df_pob[c].dtype)}
                          for c in cols_tipos],
    })
    nombre = nombre_export(dataset)
    ruta = os.path.join(DATOS_DIR, nombre)
    if exportar:
        os.makedirs(DATOS_DIR, exist_ok=True)
        df_pob.to_csv(ruta, index=False)
    if os.path.exists(ruta):
        ctx['export'] = {'nombre': nombre, 'ruta': os.path.join('datos', nombre)}
    return ctx


# --- Inspection (Clase 2 guide): rules typed on screen, results never modify the data ---

MAX_FILAS_DETALLE = 20


def reglas_vacias():
    return {'id': '', 'rangos': [], 'cruces': []}


def _numero(texto, campo):
    """Optional number typed by the user (comma or dot as decimal separator)."""
    texto = (texto or '').strip()
    if not texto:
        return None
    try:
        return float(texto.replace(',', '.'))
    except ValueError:
        raise ValueError(f'«{texto}» no es un número ({campo}).')


def _fmt(x):
    return str(int(x)) if float(x).is_integer() else str(x)


def reglas_desde_post(post, columnas):
    """Rules of the inspection form -> (reglas, errores). Empty rows are ignored."""
    reglas, errores = reglas_vacias(), []

    def columna(nombre):
        if nombre not in columnas:
            errores.append(f'La columna «{nombre}» no existe en el archivo.')
            return False
        return True

    id_col = post.get('id_columna', '').strip()
    if id_col and columna(id_col):
        reglas['id'] = id_col

    filas = zip(post.getlist('rango_col'), post.getlist('rango_min'), post.getlist('rango_max'))
    for col, mn, mx in filas:
        col = col.strip()
        if not col and not mn.strip() and not mx.strip():
            continue
        if not col:
            errores.append('Elegí la columna de cada regla de rango.')
            continue
        try:
            minimo, maximo = _numero(mn, f'mínimo de {col}'), _numero(mx, f'máximo de {col}')
        except ValueError as exc:
            errores.append(str(exc))
            continue
        if minimo is None and maximo is None:
            errores.append(f'La regla de rango de «{col}» necesita al menos un límite.')
        elif columna(col):
            reglas['rangos'].append({'columna': col, 'min': minimo, 'max': maximo})

    filas = zip(post.getlist('cruce_a'), post.getlist('cruce_op'), post.getlist('cruce_b'),
                post.getlist('cruce_ajuste'))
    for a, op, b, aj in filas:
        a, b = a.strip(), b.strip()
        if not a and not b:
            continue
        if not a or not b:
            errores.append('Cada regla entre variables necesita dos columnas.')
            continue
        if op not in fn.OPERADORES:
            errores.append(f'Operador no válido: «{op}».')
            continue
        try:
            ajuste = _numero(aj, f'ajuste de {a} {op} {b}') or 0.0
        except ValueError as exc:
            errores.append(str(exc))
            continue
        if columna(a) and columna(b):
            reglas['cruces'].append({'a': a, 'op': op, 'b': b, 'ajuste': ajuste})
    return reglas, errores


def _tabla(sub):
    """First rows of a result, as plain lists for the template."""
    vista = sub.head(MAX_FILAS_DETALLE)
    return {'total': len(sub), 'columnas': [str(c) for c in sub.columns],
            'filas': vista.astype(object).where(vista.notna(), '').values.tolist()}


def texto_rango(regla):
    col, mn, mx = regla['columna'], regla.get('min'), regla.get('max')
    if mn is not None and mx is not None:
        return f'{col} entre {_fmt(mn)} y {_fmt(mx)}'
    return f'{col} ≥ {_fmt(mn)}' if mn is not None else f'{col} ≤ {_fmt(mx)}'


def texto_cruce(regla):
    aj = regla.get('ajuste') or 0
    extra = '' if not aj else (f' + {_fmt(aj)}' if aj > 0 else f' - {_fmt(-aj)}')
    return f"{regla['a']} {regla['op']} {regla['b']}{extra}"


def inspeccion_guia(df, reglas=None):
    """Inspection protocol of the Clase 2 guide (sections 4-12) over the whole file."""
    reglas = reglas or reglas_vacias()
    categorias = []
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            continue
        grupos = fn.categorias_inconsistentes(df[c])
        if grupos:
            distintos = int(df[c].nunique(dropna=True))
            sobran = sum(len(g['variantes']) - 1 for g in grupos)
            categorias.append({'columna': c, 'grupos': grupos, 'distintos': distintos,
                               'conceptuales': distintos - sobran})
    ids = None
    if reglas.get('id') in df.columns:
        res = fn.ids_repetidos(df, reglas['id'])
        ids = {'columna': reglas['id'], 'n': res['n'], 'tabla': _tabla(res['filas'])}
    rangos = []
    for r in reglas.get('rangos', []):
        if r['columna'] in df.columns:
            valores = pd.to_numeric(df[r['columna']], errors='coerce')
            rangos.append({'regla': texto_rango(r), 'observado_min': valores.min(),
                           'observado_max': valores.max(),
                           'tabla': _tabla(fn.fuera_de_rango(df, r['columna'], r.get('min'), r.get('max')))})
    cruces = []
    for r in reglas.get('cruces', []):
        if r['a'] in df.columns and r['b'] in df.columns:
            cruces.append({'regla': texto_cruce(r),
                           'tabla': _tabla(fn.inconsistencias_entre(df, r['a'], r['op'], r['b'], r.get('ajuste', 0)))})
    return {
        'filas': len(df), 'columnas': df.shape[1],
        'faltantes': fn.faltantes(df),
        'duplicados': _tabla(df[df.duplicated(keep=False)]),
        'duplicados_exactos': int(df.duplicated().sum()),
        'ids': ids, 'rangos': rangos, 'categorias': categorias, 'cruces': cruces,
        'fechas_centinela': _fechas_centinela(df),
    }


def ruta_export_segura(nombre):
    """Absolute path of an exported df_pob file, or None if the name is not allowed."""
    if nombre != os.path.basename(nombre) or not nombre.endswith('_df_pob.csv'):
        return None
    ruta = os.path.join(DATOS_DIR, nombre)
    return ruta if os.path.isfile(ruta) else None
