"""Module 1 — Preparación (TFI Part 1: data handling and preparation)."""
import os

import pandas as pd
from django.conf import settings

import funciones as fn

DATOS_DIR = os.path.join(settings.BASE_DIR, 'datos')
MAX_VALORES_FORM = 60


def nombre_export(dataset):
    return os.path.splitext(os.path.basename(dataset))[0] + '_df_pob.csv'


def config_desde_post(post):
    """Build the preparar() config from the role form."""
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
    }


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
    ctx = {
        'inspeccion': _inspeccion(df, meta),
        'columnas': list(df.columns),
        'valores_por_columna': _valores_por_columna(df),
        'codigos_sugeridos': ', '.join(_codigos_sugeridos(df)),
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
    es_limpieza = ('Códigos', 'a numérico', 'O a categoría')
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
                          for c in [config['roles'][r] for r in fn.ROLES] + ['B', 'w_grupo', 'o_3']],
    })
    nombre = nombre_export(dataset)
    ruta = os.path.join(DATOS_DIR, nombre)
    if exportar:
        os.makedirs(DATOS_DIR, exist_ok=True)
        df_pob.to_csv(ruta, index=False)
    if os.path.exists(ruta):
        ctx['export'] = {'nombre': nombre, 'ruta': os.path.join('datos', nombre)}
    return ctx


def ruta_export_segura(nombre):
    """Absolute path of an exported df_pob file, or None if the name is not allowed."""
    if nombre != os.path.basename(nombre) or not nombre.endswith('_df_pob.csv'):
        return None
    ruta = os.path.join(DATOS_DIR, nombre)
    return ruta if os.path.isfile(ruta) else None
