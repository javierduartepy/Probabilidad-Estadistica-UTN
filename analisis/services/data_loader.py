import os
import pandas as pd
import numpy as np
from django.conf import settings

import funciones as fn

DATASETS_DIR = os.path.join(settings.MEDIA_ROOT, 'datasets')
EXTENSIONES = ('.csv', '.xlsx', '.xls', '.json', '.parquet')

def guardar_dataset(archivo):
    os.makedirs(DATASETS_DIR, exist_ok=True)
    ruta = os.path.join(DATASETS_DIR, archivo.name)
    with open(ruta, 'wb+') as destino:
        for chunk in archivo.chunks():
            destino.write(chunk)
    return archivo.name

def eliminar_dataset(nombre):
    """Delete an uploaded dataset; only names currently listed are allowed."""
    if not nombre or nombre not in listar_datasets():
        return False
    os.remove(os.path.join(DATASETS_DIR, nombre))
    return True

def listar_datasets():
    if not os.path.exists(DATASETS_DIR):
        return []
    return sorted([f for f in os.listdir(DATASETS_DIR) if f.lower().endswith(EXTENSIONES)])

def leer_archivo_con_meta(nombre_archivo):
    """Read a dataset and report how it was read: (df, {'funcion', 'encoding', 'sep'})."""
    if not nombre_archivo:
        return None, {}
    ruta = os.path.join(DATASETS_DIR, nombre_archivo)
    if not os.path.exists(ruta):
        return None, {}

    nombre = nombre_archivo.lower()
    if nombre.endswith(('.xlsx', '.xls')):
        return pd.read_excel(ruta), {'funcion': 'pd.read_excel', 'encoding': '-', 'sep': '-'}
    if nombre.endswith('.json'):
        return pd.read_json(ruta), {'funcion': 'pd.read_json', 'encoding': '-', 'sep': '-'}
    if nombre.endswith('.parquet'):
        try:
            return pd.read_parquet(ruta), {'funcion': 'pd.read_parquet', 'encoding': '-', 'sep': '-'}
        except ImportError:
            return None, {'error': 'Para leer .parquet hace falta instalar pyarrow.'}

    # Prueba combinaciones de codificación y separador típicas de portales argentinos
    for enc in ['utf-8', 'latin-1', 'cp1252']:
        for sep in [',', ';', '\t']:
            try:
                df = pd.read_csv(ruta, encoding=enc, sep=sep)
                if df.shape[1] > 1 and len(df) > 0:
                    return df, {'funcion': 'pd.read_csv', 'encoding': enc,
                                'sep': {'\t': 'tabulador'}.get(sep, sep)}
            except Exception:
                continue
    return None, {}

def leer_archivo_df(nombre_archivo):
    return leer_archivo_con_meta(nombre_archivo)[0]

def dataset_activo(request):
    """Name of the active dataset (falls back to the first available one)."""
    disponibles = listar_datasets()
    activo = request.session.get('dataset_activo')
    if not activo or activo not in disponibles:
        activo = disponibles[0] if disponibles else None
        if activo:
            request.session['dataset_activo'] = activo
    return activo, disponibles

def ajustes_limpieza(request, activo):
    """Cleaning chosen in Módulo 1 for the active file: work-table columns, identifier columns
    (typed 'Identificador' in Clasificación de variables) and the two switches."""
    sel = request.session.get('tabla_modulo1', {}).get(activo) or {}
    cols = list(sel.get('columnas', []))
    tipos = (request.session.get('registros_modulo1', {}).get(activo) or {}).get('tipos', {})
    ids = [c for c in cols if 'Identificador' in ([tipos.get(c)] if isinstance(tipos.get(c), str)
                                                  else (tipos.get(c) or []))]
    elegido = request.session.get('limpieza_modulo1', {}).get(activo) or {}
    return {'columnas': cols, 'identificadores': ids,
            'ocultar_repetidas': bool(elegido.get('ocultar_repetidas')),
            'completar_sn': bool(elegido.get('completar_sn'))}

def aplicar_limpieza(df, ajustes):
    """Apply the chosen cleaning in memory: hide repeated rows first, then fill the empty cells."""
    ids = [c for c in ajustes['identificadores'] if c in df.columns]
    if ajustes['ocultar_repetidas'] and ids:
        df = df[~fn.filas_repetidas(df, ids)]
    cols = [c for c in ajustes['columnas'] if c in df.columns]
    if ajustes['completar_sn'] and cols:
        df = fn.completar_vacios(df, cols)
    return df

def obtener_df_filtrado(request):
    activo, disponibles = dataset_activo(request)

    df = leer_archivo_df(activo)
    if df is None:
        return None, None, disponibles, {}
    df = aplicar_limpieza(df, ajustes_limpieza(request, activo))

    # Extraer opciones disponibles para los controles de filtro
    filtros_meta = {
        'tiene_edad': 'edad' in df.columns and pd.api.types.is_numeric_dtype(df['edad']),
        'edad_min_pob': int(df['edad'].min()) if 'edad' in df.columns and pd.api.types.is_numeric_dtype(df['edad']) else 0,
        'edad_max_pob': int(df['edad'].max()) if 'edad' in df.columns and pd.api.types.is_numeric_dtype(df['edad']) else 100,
        'tiene_sexo': 'sexo' in df.columns,
        'sexos': sorted(df['sexo'].dropna().unique().tolist()) if 'sexo' in df.columns else [],
        'tiene_ministerio': 'ministerio' in df.columns,
        'ministerios': sorted(df['ministerio'].dropna().unique().tolist()) if 'ministerio' in df.columns else [],
    }

    # Aplicar filtros ingresados por el usuario vía GET
    df_filtrado = df.copy()
    edad_min = request.GET.get('edad_min')
    edad_max = request.GET.get('edad_max')
    sexo_sel = request.GET.get('sexo_filtro')
    min_sel = request.GET.get('ministerio_filtro')

    if filtros_meta['tiene_edad']:
        if edad_min and edad_min.isdigit():
            df_filtrado = df_filtrado[df_filtrado['edad'] >= int(edad_min)]
        if edad_max and edad_max.isdigit():
            df_filtrado = df_filtrado[df_filtrado['edad'] <= int(edad_max)]

    if filtros_meta['tiene_sexo'] and sexo_sel and sexo_sel != 'TODOS':
        df_filtrado = df_filtrado[df_filtrado['sexo'] == sexo_sel]

    if filtros_meta['tiene_ministerio'] and min_sel and min_sel != 'TODOS':
        df_filtrado = df_filtrado[df_filtrado['ministerio'] == min_sel]

    filtros_meta['valores_actuales'] = {
        'edad_min': edad_min or filtros_meta['edad_min_pob'],
        'edad_max': edad_max or filtros_meta['edad_max_pob'],
        'sexo_filtro': sexo_sel or 'TODOS',
        'ministerio_filtro': min_sel or 'TODOS',
        'registros_filtrados': len(df_filtrado),
        'registros_totales': len(df),
    }

    return df_filtrado, activo, disponibles, filtros_meta