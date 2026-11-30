import json
import re
import math
from itertools import zip_longest

import pandas as pd
from django.shortcuts import render, redirect
from django.contrib import messages
from urllib.parse import urlencode
from django.http import FileResponse, Http404, HttpResponse
from django.utils import timezone
from django.utils.html import format_html, format_html_join
from django.views.decorators.http import require_POST
from .services.data_loader import guardar_dataset, eliminar_dataset as borrar_dataset, obtener_df_filtrado, leer_archivo_con_meta, dataset_activo, listar_datasets, EXTENSIONES, ajustes_limpieza, aplicar_limpieza
from .services import modulo1_preparacion
from .services import unidad2_descriptiva as descriptiva
from .services.comparador import comparar_datasets
import funciones as fn

def subir_dataset(request):
    if request.method == 'POST' and request.FILES.getlist('archivo_csv'):
        guardados = []
        for archivo in request.FILES.getlist('archivo_csv'):
            if not archivo.name.lower().endswith(EXTENSIONES):
                messages.error(request, f'"{archivo.name}" no tiene un formato admitido ({", ".join(EXTENSIONES)}).')
                continue
            guardados.append(guardar_dataset(archivo))
        if guardados:
            nombres = ', '.join(f'"{n}"' for n in guardados)
            if request.POST.get('activar') == '0':
                messages.success(request, f'Cargados: {nombres}. Elegí cuál usar en la lista.')
            else:
                request.session['dataset_activo'] = guardados[-1]
                messages.success(request, f'Cargados: {nombres}. Activo: "{guardados[-1]}".')
    return redirect(request.META.get('HTTP_REFERER', 'dashboard'))

@require_POST
def eliminar_dataset(request):
    nombre = request.POST.get('dataset_nombre', '')
    if borrar_dataset(nombre):
        if request.session.get('dataset_activo') == nombre:
            del request.session['dataset_activo']
        messages.success(request, f'Archivo "{nombre}" eliminado.')
    else:
        messages.error(request, 'No se pudo eliminar: el archivo no está en la lista.')
    return redirect(request.META.get('HTTP_REFERER', 'modulo1'))

def seleccionar_dataset(request):
    if request.method == 'POST' and request.POST.get('dataset_nombre'):
        request.session['dataset_activo'] = request.POST.get('dataset_nombre')
    return redirect(request.META.get('HTTP_REFERER', 'dashboard'))

def _contexto_base(request):
    df, activo, disponibles, filtros = obtener_df_filtrado(request)
    return df, {
        'dataset_activo': activo,
        'datasets_disponibles': disponibles,
        'filtros': filtros,
        'tiene_datos': df is not None and len(df) > 0,
    }

FILAS_POR_PAGINA_PANEL = 50

def dashboard(request):
    """Panel principal: import files, choose which one to use and browse all its rows, paginated."""
    df, ctx = _contexto_base(request)
    if df is not None:
        ctx['filas'], ctx['columnas'] = df.shape
        total = len(df)
        paginas = max(1, -(-total // FILAS_POR_PAGINA_PANEL))
        try:
            pagina = min(max(int(request.GET.get('pagina', 1)), 1), paginas)
        except ValueError:
            pagina = 1
        desde = (pagina - 1) * FILAS_POR_PAGINA_PANEL
        vista = df.iloc[desde:desde + FILAS_POR_PAGINA_PANEL]
        ctx['encabezados'] = [str(c) for c in df.columns]
        ctx['filas_tabla'] = vista.astype(object).where(vista.notna(), '').values.tolist()
        ctx['pagina_info'] = {'total': total, 'desde': desde + 1 if total else 0, 'hasta': desde + len(vista),
                              'pagina': pagina, 'paginas': paginas, 'numeros': _numeros_pagina(pagina, paginas)}
    elif ctx['datasets_disponibles']:
        activo, _ = dataset_activo(request)
        _df, meta = leer_archivo_con_meta(activo)
        ctx['error_lectura'] = meta.get('error') or f'No se pudo leer "{activo}".'
    return render(request, 'analisis/dashboard.html', ctx)

def vista_modulo1(request):
    activo, disponibles = dataset_activo(request)
    df, meta = leer_archivo_con_meta(activo)
    ctx = {'dataset_activo': activo, 'datasets_disponibles': disponibles,
           'tiene_datos': df is not None and len(df) > 0, 'data': None,
           'error_lectura': meta.get('error') if activo and df is None else None}
    if not ctx['tiene_datos']:
        return render(request, 'analisis/modulo1.html', ctx)

    configs = request.session.get('config_modulo1', {})
    if request.method == 'POST':
        config = modulo1_preparacion.config_desde_post(request.POST)
        configs[activo] = config
        request.session['config_modulo1'] = configs
        resultado = modulo1_preparacion.procesar_modulo1(df, meta, activo, config, exportar=True)
        if 'error' not in resultado:
            messages.success(request, f"df_pob preparada ({resultado['n_final']} filas) y exportada a "
                                      f"{resultado['export']['ruta']}.")
        return redirect('modulo1')

    ctx['data'] = modulo1_preparacion.procesar_modulo1(df, meta, activo, configs.get(activo))
    ajustes = ajustes_limpieza(request, activo)
    original, df = df, aplicar_limpieza(df, ajustes)
    ctx.update(_tabla_armada(request, df, activo))
    descripciones = ctx['tabla_sel'].get('descripciones', {})
    for d in ctx['data']['inspeccion']['dtypes']:
        d['descripcion'] = descripciones.get(d['columna'], '')
    if ctx.get('tabla_columnas'):
        ctx['registros'] = _registros(request, df, activo, ctx['tabla_columnas'])
        ctx['limpieza'] = _limpieza(original, ajustes, ctx['tabla_vacios'])
    return render(request, 'analisis/modulo1.html', ctx)

def _leer_activo(request):
    """Active file as Módulo 1 sees it: read from disk with the chosen cleaning applied in memory."""
    activo, _ = dataset_activo(request)
    df, _meta = leer_archivo_con_meta(activo)
    if df is not None:
        df = aplicar_limpieza(df, ajustes_limpieza(request, activo))
    return activo, df

def _limpieza(original, ajustes, vacios):
    """State of the 'Ocultar filas repetidas' and 'Completar con S/N' buttons."""
    ids = [c for c in ajustes['identificadores'] if c in original.columns]
    return {'identificadores': ids,
            'repetidas': int(fn.filas_repetidas(original, ids).sum()) if ids else 0,
            'ocultas': ajustes['ocultar_repetidas'] and bool(ids),
            'completado': ajustes['completar_sn'],
            'hay_vacios': any(v['vacios'] for v in vacios)}

def _guardar_limpieza(request, activo, clave, valor):
    limpieza = request.session.get('limpieza_modulo1', {})
    limpieza[activo] = {**(limpieza.get(activo) or {}), clave: valor}
    request.session['limpieza_modulo1'] = limpieza

@require_POST
def ocultar_repetidas_modulo1(request):
    """Toggle hiding the rows that repeat an identifier (they leave the data used by every module)."""
    activo, _ = dataset_activo(request)
    ajustes = ajustes_limpieza(request, activo)
    if not ajustes['identificadores']:
        messages.error(request, 'Marcá una columna como Identificador en Clasificación de variables.')
        return redirect('modulo1')
    ocultar = not ajustes['ocultar_repetidas']
    _guardar_limpieza(request, activo, 'ocultar_repetidas', ocultar)
    messages.success(request, 'Filas repetidas ocultas.' if ocultar else 'Filas repetidas visibles otra vez.')
    return redirect('modulo1')

@require_POST
def completar_sn_modulo1(request):
    """Fill the empty cells of the work table: 'S/N' in text columns, '-' in numeric ones."""
    activo, _ = dataset_activo(request)
    if not ajustes_limpieza(request, activo)['columnas']:
        messages.error(request, 'Primero armá tu tabla de trabajo.')
        return redirect('modulo1')
    _guardar_limpieza(request, activo, 'completar_sn', True)
    messages.success(request, 'Vacíos completados con S/N (texto) y - (números).')
    return redirect('modulo1')

# Roles of the 'Asignar roles' modal. 'tipo' and 'uso' are verbatim from the TFI table;
# the remaining keys are a plain-language expansion.
ROLES_TABLA = [
    {'rol': 'X', 'tipo': 'Cuantitativa continua', 'uso': 'Descriptiva univariada y bivariada',
     'explicacion': 'Número continuo (puede tener decimales).',
     'para': 'promedio, desvío, gráficos y relación con otra variable.',
     'ejemplo': 'monto de una compra, tiempo de respuesta de una API, peso al nacer.',
     'elegi': 'Elegí una columna numérica con decimales o medidas (en pandas: float64, o int64 si es una medida como la edad).'},
    {'rol': 'W', 'tipo': 'Cuantitativa discreta', 'uso': 'Descriptiva, evidencia en Bayes',
     'explicacion': 'Número que se cuenta (enteros: 0, 1, 2…).',
     'para': 'descriptiva y como evidencia en Bayes.',
     'ejemplo': 'cantidad de productos, días de internación, goles.',
     'elegi': 'Elegí una columna numérica entera que cuente algo (en pandas: int64).'},
    {'rol': 'G', 'tipo': 'Cualitativa nominal (2 o 3 categorías)', 'uso': 'Contingencia, comparación de grupos, Bayes',
     'explicacion': 'Grupo de 2 o 3 categorías, sin orden.',
     'para': 'tablas de contingencia, comparar grupos, Bayes.',
     'ejemplo': 'tipo de cliente, sistema operativo, local / visitante.',
     'elegi': 'Elegí una columna de texto con solo 2 o 3 valores distintos (en pandas: object).'},
    {'rol': 'O', 'tipo': 'Cualitativa ordinal (3 o más categorías)',
     'uso': 'Frecuencias acumuladas, partición para probabilidad total y Bayes',
     'explicacion': 'Categorías con orden (3 o más).',
     'para': 'frecuencias acumuladas, probabilidad total y Bayes.',
     'ejemplo': 'nivel de satisfacción, severidad de un bug, categoría de riesgo.',
     'elegi': 'Elegí una columna de texto con 3 o más valores que tengan un orden '
              '(en pandas: object; después se convierte en categoría ordenada).'},
    {'rol': 'B', 'tipo': 'Evento binario de interés (“éxito”)', 'uso': 'Probabilidad, Bernoulli, binomial, hipergeométrica',
     'explicacion': 'Sí / No: el «éxito» que vas a estudiar.',
     'para': 'probabilidad, Bernoulli, binomial, hipergeométrica.',
     'nota': 'Su proporción en la base debe estar entre 2 % y 50 %.',
     'ejemplo': 'fraude, abandono del cliente, reingreso hospitalario.',
     'elegi': 'Elegí una columna con dos valores tipo sí / no (sí/no, 0/1, verdadero/falso), '
              'o una de la que se pueda sacar esa condición.'},
    {'rol': 'U', 'tipo': 'Unidad de agrupamiento', 'uso': 'Conteos por unidad (PMF empírica, Poisson)',
     'explicacion': 'Lo que agrupa varias filas.',
     'para': 'conteos por unidad (PMF empírica, Poisson).',
     'nota': 'Si no hay una unidad natural, se puede usar el tiempo (día u hora).',
     'ejemplo': 'cliente, sucursal, partido, servidor.',
     'elegi': 'Elegí una columna de texto o código que se repita en muchas filas (en pandas: object o int64).'},
]

def _roles_asignados(request, activo, columnas_tabla):
    """Roles chosen for the work table (all optional, a column may fill several roles);
    a column no longer in the table counts as unassigned."""
    if not columnas_tabla:
        return {}
    guardados = request.session.get('roles_modulo1', {}).get(activo) or {}
    roles = []
    for r in ROLES_TABLA:
        col = guardados.get(r['rol'], '')
        roles.append({**r, 'columna': col if col in columnas_tabla else ''})
    return {'roles_tabla': roles, 'tiene_roles': any(r['columna'] for r in roles)}

def _columnas_tabla_trabajo(request, activo, df):
    """Current work-table columns of the active file (same filter as _tabla_armada)."""
    if df is None:
        return []
    sel = request.session.get('tabla_modulo1', {}).get(activo) or {'columnas': []}
    return [c for c in sel['columnas'] if c in df.columns]

def vista_parametrizar(request):
    """'Parametrizar' module: the roles of the active file's work table (moved out of 1. Preparación)."""
    activo, disponibles = dataset_activo(request)
    df, _meta = leer_archivo_con_meta(activo)
    columnas = _columnas_tabla_trabajo(request, activo, df)
    ctx = {'dataset_activo': activo, 'datasets_disponibles': disponibles, 'tabla_columnas': columnas}
    ctx.update(_roles_asignados(request, activo, columnas))
    return render(request, 'analisis/parametrizar.html', ctx)

@require_POST
def asignar_roles_modulo1(request):
    activo, _ = dataset_activo(request)
    df, _meta = leer_archivo_con_meta(activo)
    columnas = _columnas_tabla_trabajo(request, activo, df)
    if not columnas:
        messages.error(request, 'Primero armá tu tabla de trabajo.')
        return redirect('parametrizar')
    elegidos = {r['rol']: request.POST.get(f"asignar_{r['rol']}", '').strip() for r in ROLES_TABLA}
    usados = [c for c in elegidos.values() if c]
    ajena = next((c for c in usados if c not in columnas), None)
    if ajena is not None:
        messages.error(request, f'La columna «{ajena}» no está en tu tabla de trabajo.')
    elif not usados:
        messages.error(request, 'Elegí al menos una columna para algún rol.')
    else:
        roles = request.session.get('roles_modulo1', {})
        roles[activo] = elegidos
        request.session['roles_modulo1'] = roles
        messages.success(request, 'Roles asignados.')
    return redirect('parametrizar')

@require_POST
def eliminar_roles_modulo1(request):
    activo, _ = dataset_activo(request)
    roles = request.session.get('roles_modulo1', {})
    if roles.pop(activo, None) is not None:
        request.session['roles_modulo1'] = roles
        messages.success(request, 'Roles eliminados.')
    return redirect('parametrizar')

def _tabla_armada(request, df, activo):
    """Columns/top chosen in the 'Armar tabla' modal for the active file, and the resulting table."""
    sel = request.session.get('tabla_modulo1', {}).get(activo) or {'columnas': [], 'top': 5}
    ctx = {'tabla_sel': sel}
    cols = [c for c in sel['columnas'] if c in df.columns]
    if cols:
        ctx['tabla_vacios'] = _vacios_por_columna(df, cols)
        base = df[cols]
        col = request.GET.get('col', '')
        q = request.GET.get('q', '').strip()
        filtro = {}
        if col in cols and q:
            texto = df[col].astype(object).where(df[col].notna(), '').astype(str)
            mascara = texto.str.contains(q, case=False, regex=False)
            if ',' in q:  # decimals are displayed with a comma but stored with a dot
                mascara |= texto.str.contains(q.replace(',', '.'), case=False, regex=False)
            base = base[mascara]
            filtro = {'col': col, 'q': q}
        ctx['tabla_filtro'] = filtro
        ctx['tabla_qs'] = urlencode(filtro)
        total = len(base)
        por_pagina = sel['top']
        paginas = max(1, -(-total // por_pagina))
        try:
            pagina = min(max(int(request.GET.get('pagina', 1)), 1), paginas)
        except ValueError:
            pagina = 1
        desde = (pagina - 1) * por_pagina
        vista = base.iloc[desde:desde + por_pagina]
        ctx['tabla_columnas'] = cols
        descripciones = sel.get('descripciones', {})
        ctx['tabla_encabezados'] = [{'columna': c, 'descripcion': descripciones.get(c, '')} for c in cols]
        ctx['tabla_filas'] = vista.astype(object).where(vista.notna(), '').values.tolist()
        ctx['tabla_info'] = {'total': total, 'total_archivo': len(df), 'columnas': len(cols),
                             'desde': desde + 1 if total else 0,
                             'hasta': desde + len(vista), 'pagina': pagina, 'paginas': paginas,
                             'numeros': _numeros_pagina(pagina, paginas)}
    return ctx

def _vacios_por_columna(df, cols):
    """Null or blank cells of each chosen column over the whole file (informative only)."""
    total = len(df)
    filas = []
    for c in cols:
        s = df[c]
        vacios = s.isna() | s.astype(str).str.strip().eq('')
        n = int(vacios.sum())
        filas.append({'columna': c, 'vacios': n, 'pct': round(n / total * 100, 2) if total else 0.0})
    return filas

# --- Registros: Clase 2 guide steps over the work table (detect and inform only) ---

TIPOS_ESTADISTICOS = ['Identificador', 'Cualitativa nominal', 'Cualitativa ordinal',
                      'Cuantitativa discreta', 'Cuantitativa continua']
LIMITE_VER = 20

# Reference shown in 'Clasificación de variables'; each row lists the work-table columns suggested for it.
REFERENCIA_TIPOS = [
    {'tipo': 'Identificador',
     'que_es': 'Etiqueta que distingue cada registro. Aunque sea un número, no se hacen cuentas con él.'},
    {'tipo': 'Cualitativa nominal', 'que_es': 'Categorías sin orden entre sí.'},
    {'tipo': 'Cualitativa ordinal', 'que_es': 'Categorías con un orden natural (de menor a mayor).'},
    {'tipo': 'Cuantitativa discreta', 'que_es': 'Números que se cuentan: valores enteros, sin intermedios.'},
    {'tipo': 'Cuantitativa continua', 'que_es': 'Números que se miden: pueden tener decimales.'},
]
NOMBRES_ID = {'id', 'cuil', 'cuit', 'dni', 'cuof', 'legajo', 'codigo', 'cod'}
PATRON_FECHA = r'^\s*\d{1,4}[/-]\d{1,2}[/-]\d{1,4}'

def _es_identificador(nombre):
    return bool(set(re.split(r'[^a-z0-9]+', str(nombre).lower())) & NOMBRES_ID)

def _es_fecha(serie):
    texto = serie.dropna().astype(str)
    return bool(len(texto)) and texto.str.match(PATRON_FECHA).mean() > 0.8

def _sugerencias(df, cols):
    """{statistical type: proposed work-table columns}. A column may fit several types
    (edad is discrete when counted in years and continuous when measured)."""
    sug = {r['tipo']: [] for r in REFERENCIA_TIPOS}
    for c in cols:
        serie = df[c]
        if _es_identificador(c):
            sug['Identificador'].append(c)
        elif pd.api.types.is_bool_dtype(serie):
            sug['Cualitativa nominal'].append(c)
        elif pd.api.types.is_numeric_dtype(serie):
            if pd.api.types.is_integer_dtype(serie):
                sug['Cuantitativa discreta'].append(c)
            sug['Cuantitativa continua'].append(c)
            sug['Cualitativa ordinal'].append(f'{c} (agrupada en rangos)')
        elif _es_fecha(serie):
            # a date is a point on a time line: continuous when measuring durations, ordinal when only ordering
            sug['Cualitativa ordinal'].append(f'{c} (fecha: para ordenar)')
            sug['Cuantitativa continua'].append(f'{c} (fecha: para medir duraciones)')
        else:
            sug['Cualitativa nominal'].append(c)
            if 3 <= serie.nunique(dropna=True) <= 10:
                sug['Cualitativa ordinal'].append(f'{c} (si sus categorías tienen orden)')
    if not sug['Identificador']:
        del_archivo = [c for c in df.columns if _es_identificador(c)]
        if del_archivo:
            sug['Identificador'].append(f"{', '.join(del_archivo)} (en el archivo, no en tu tabla)")
    return sug

def _es_numerica(serie):
    return pd.api.types.is_numeric_dtype(serie) and not pd.api.types.is_bool_dtype(serie)

def _es_texto(serie):
    return pd.api.types.is_object_dtype(serie) or pd.api.types.is_string_dtype(serie)

def _num_texto(v):
    """Number as typed in an input: 18.0 -> '18', 1.5 -> '1.5', None -> ''."""
    if v is None:
        return ''
    return str(int(v)) if float(v).is_integer() else str(v)

def _numero(texto):
    """Parse a typed number (comma or dot as decimal mark); '' -> None; ValueError otherwise."""
    t = (texto or '').strip().replace(',', '.')
    if not t:
        return None
    v = float(t)
    if not math.isfinite(v):
        raise ValueError(t)
    return v

def _detalle(filas, cols):
    """Rows for a 'Ver' table as plain lists, cut at LIMITE_VER."""
    vista = filas[cols].head(LIMITE_VER)
    return {'columnas': list(cols), 'filas': vista.astype(object).where(vista.notna(), '').values.tolist(),
            'total': len(filas), 'mostradas': len(vista)}

def _registros(request, df, activo, cols):
    """Guide steps 6, 10 and 11 over the work-table columns and all the file rows.
    Rangos (guide §9) is not part of Registros: this section is only preparation.
    Saved settings that refer to columns no longer in the table are ignored."""
    guardado = request.session.get('registros_modulo1', {}).get(activo) or {}
    numericas = [c for c in cols if _es_numerica(df[c])]

    tipos_guardados = guardado.get('tipos', {})
    tipos = []
    for c in cols:
        elegidos = tipos_guardados.get(c) or []
        elegidos = [elegidos] if isinstance(elegidos, str) else list(elegidos)  # older saves held one type
        permitidos = _tipos_permitidos(df[c])
        tipos.append({'columna': c, 'dtype': str(df[c].dtype), 'tipos': elegidos, 'permitidos': permitidos,
                      'permitidos_json': json.dumps(permitidos, ensure_ascii=False)})
    sugeridas = _sugerencias(df, cols)
    sugerencias = [{**ref, 'columnas': sugeridas[ref['tipo']]} for ref in REFERENCIA_TIPOS]

    categorias = []
    for c in cols:
        if _es_numerica(df[c]) or not _es_texto(df[c]):
            continue
        texto = df[c].dropna().astype(str)
        categorias.append({'columna': c, 'python': int(texto.nunique()),
                           'conceptuales': int(texto.map(fn.normalizar_texto).nunique()),
                           'grupos': fn.categorias_inconsistentes(df[c])})

    reglas = []
    for r in guardado.get('reglas', []):
        if r['a'] not in numericas or r['b'] not in numericas:
            continue
        filas = fn.inconsistencias_entre(df, r['a'], r['op'], r['b'], r['ajuste'])
        texto = f"{r['a']} {r['op']} {r['b']}"
        if r['ajuste']:
            texto += f" + ({_num_texto(r['ajuste'])})"
        reglas.append({'a': r['a'], 'op': r['op'], 'b': r['b'], 'ajuste': _num_texto(r['ajuste']),
                       'texto': texto, 'n': len(filas), 'detalle': _detalle(filas, cols)})

    return {'tipos': tipos, 'tipos_opciones': TIPOS_ESTADISTICOS, 'sugerencias': sugerencias, 'categorias': categorias,
            'reglas': reglas, 'columnas_numericas': numericas, 'operadores': list(fn.OPERADORES)}

def _tipos_permitidos(serie):
    """Statistical types allowed by the pandas dtype: text can't be quantitative and a column with
    decimals can't be discrete, an identifier or nominal codes."""
    if pd.api.types.is_bool_dtype(serie):
        return ['Cualitativa nominal']
    if pd.api.types.is_numeric_dtype(serie):
        if (serie.dropna() % 1 == 0).all():
            return list(TIPOS_ESTADISTICOS)
        return ['Cualitativa ordinal', 'Cuantitativa continua']
    if _es_fecha(serie):
        return ['Cualitativa ordinal', 'Cuantitativa continua']
    return ['Identificador', 'Cualitativa nominal', 'Cualitativa ordinal']

def _motivo_no_permitido(serie):
    if pd.api.types.is_bool_dtype(serie):
        return f'es verdadero/falso ({serie.dtype})'
    if pd.api.types.is_numeric_dtype(serie):
        return f'tiene decimales ({serie.dtype})'
    if _es_fecha(serie):
        return 'es una fecha'
    return f'es texto ({serie.dtype})'

def _tipos_desde_post(post, df, cols):
    """Validate one 'Escoger' of 'Clasificación de variables': (column, [statistical types])."""
    col = post.get('columna', '')
    if col not in cols:
        raise ValueError(f'La columna «{col}» no está en tu tabla de trabajo.')
    elegidos = list(dict.fromkeys(t for t in post.getlist('tipo_estadistico') if t))
    permitidos = _tipos_permitidos(df[col])
    for tipo in elegidos:
        if tipo not in TIPOS_ESTADISTICOS:
            raise ValueError(f'El tipo «{tipo}» no es válido.')
        if tipo not in permitidos:
            raise ValueError(f'No se puede asignar «{tipo}» a «{col}»: {_motivo_no_permitido(df[col])}.')
    return col, [t for t in TIPOS_ESTADISTICOS if t in elegidos]

def _registros_desde_post(post, df, cols):
    """Validate the 'Registros' form; raise ValueError with a Spanish message on the first problem."""
    numericas = [c for c in cols if _es_numerica(df[c])]

    def exigir(col, numerica=False):
        if col not in cols:
            raise ValueError(f'La columna «{col}» no está en tu tabla de trabajo.')
        if numerica and col not in numericas:
            raise ValueError(f'La columna «{col}» no es numérica.')

    reglas = []
    filas = zip_longest(post.getlist('regla_a'), post.getlist('regla_op'), post.getlist('regla_b'),
                        post.getlist('regla_ajuste'), fillvalue='')
    for i, (a, op, b, ajuste) in enumerate(filas, start=1):
        a, op, b, ajuste = a.strip(), op.strip(), b.strip(), ajuste.strip()
        if not a and not b and not ajuste:
            continue  # empty row: no rule
        if not a or not b:
            raise ValueError(f'Completá las dos columnas de la regla {i}.')
        exigir(a, numerica=True)
        exigir(b, numerica=True)
        if op not in fn.OPERADORES:
            raise ValueError(f'El operador «{op}» no es válido.')
        try:
            valor = _numero(ajuste)
        except ValueError:
            raise ValueError(f'El ajuste de la regla {i} no es un número: «{ajuste}».')
        reglas.append({'a': a, 'op': op, 'b': b, 'ajuste': valor or 0})

    return {'reglas': reglas}

@require_POST
def guardar_registros_modulo1(request):
    activo, df = _leer_activo(request)
    columnas = _columnas_tabla_trabajo(request, activo, df)
    if not columnas:
        messages.error(request, 'Primero armá tu tabla de trabajo.')
        return redirect('modulo1')
    _guardar_en_registros(request, activo, 'Registros guardados.',
                          lambda: _registros_desde_post(request.POST, df, columnas))
    return redirect('modulo1')

def _guardar_en_registros(request, activo, mensaje, leer):
    """Merge the validated settings into the saved ones of the active file; other settings are kept."""
    try:
        nuevos = leer()
    except ValueError as e:
        messages.error(request, str(e))
        return
    registros = request.session.get('registros_modulo1', {})
    registros[activo] = {**(registros.get(activo) or {}), **nuevos}
    request.session['registros_modulo1'] = registros
    messages.success(request, mensaje)

@require_POST
def guardar_clasificacion_modulo1(request):
    activo, df = _leer_activo(request)
    columnas = _columnas_tabla_trabajo(request, activo, df)
    if not columnas:
        messages.error(request, 'Primero armá tu tabla de trabajo.')
        return redirect('modulo1')
    def leer():
        col, elegidos = _tipos_desde_post(request.POST, df, columnas)
        guardado = request.session.get('registros_modulo1', {}).get(activo) or {}
        tipos = {**guardado.get('tipos', {}), col: elegidos}
        return {'tipos': {c: t for c, t in tipos.items() if t}}

    _guardar_en_registros(request, activo, 'Clasificación guardada.', leer)
    return redirect('modulo1')

def _numeros_pagina(actual, paginas):
    """Page numbers to show: first, last and two around the current one; None marks a gap."""
    visibles = sorted({1, paginas, *range(max(1, actual - 2), min(paginas, actual + 2) + 1)})
    numeros = []
    for n in visibles:
        if numeros and n - numeros[-1] > 1:
            numeros.append(None)
        numeros.append(n)
    return numeros

@require_POST
def armar_tabla_modulo1(request):
    activo, _ = dataset_activo(request)
    df, _meta = leer_archivo_con_meta(activo)
    if df is None:
        messages.error(request, 'No hay un archivo en uso.')
        return redirect('modulo1')
    columnas = [c for c in request.POST.getlist('columnas') if c in df.columns]
    try:
        top = int(request.POST.get('top', ''))
    except ValueError:
        top = 0
    if not columnas:
        messages.error(request, 'Elegí al menos una columna del archivo.')
    elif top < 1:
        messages.error(request, 'El Top debe ser un número entero positivo.')
    else:
        tablas = request.session.get('tabla_modulo1', {})
        descripciones = {c: d.strip() for c, d in zip(request.POST.getlist('desc_columna'),
                                                     request.POST.getlist('descripcion'))
                         if c in columnas and d.strip()}
        tablas[activo] = {'columnas': columnas, 'top': top, 'descripciones': descripciones}
        request.session['tabla_modulo1'] = tablas
        if request.POST.get('volver') == 'modulo2':  # 'Editar tabla' opened from 2. Descriptiva
            return redirect('modulo2')
    return redirect('modulo1')

@require_POST
def eliminar_tabla_modulo1(request):
    activo, _ = dataset_activo(request)
    tablas = request.session.get('tabla_modulo1', {})
    if tablas.pop(activo, None) is not None:
        request.session['tabla_modulo1'] = tablas
        messages.success(request, 'Tabla de trabajo eliminada.')
    return redirect('modulo1')

def dimensiones_modulo1(request):
    """HTML fragment for the 'Info' modal: the original file's shape, dtypes, nulls and duplicates."""
    nombre = request.GET.get('archivo', '')
    if not nombre or nombre not in listar_datasets():
        raise Http404('Archivo no encontrado')
    try:
        df, meta = leer_archivo_con_meta(nombre)
    except Exception:
        df, meta = None, {}
    if df is None:
        return HttpResponse(format_html('<div class="alert alert-danger py-2 small mb-0">{}</div>',
                                        meta.get('error') or 'No se pudo leer el archivo.'), status=422)
    filas, columnas = df.shape
    tipos = format_html_join('', '<tr><td>{}</td><td>{}</td></tr>',
                             ((c, str(t)) for c, t in df.dtypes.items()))
    con_nulos = int(df.isna().any(axis=1).sum())
    # Duplicates: records repeating the reference column. The user picks it with 'Escoger columna de
    # referencia'; by default the file's ID column, or cuil when there is no ID column.
    # Several columns form a composite key; rows whose key columns are all empty are not counted.
    # The chosen columns are saved per file in the session and reused every time Info opens.
    referencia = [c for c in dict.fromkeys(request.GET.getlist('referencia')) if c in df.columns]
    guardadas = request.session.get('referencia_modulo1', {})
    if referencia:
        guardadas[nombre] = referencia
        request.session['referencia_modulo1'] = guardadas
    else:
        referencia = [c for c in guardadas.get(nombre, []) if c in df.columns]
    if not referencia:
        defecto = next((c for c in df.columns if str(c).strip().lower() == 'id'),
                       'cuil' if 'cuil' in df.columns else None)
        referencia = [defecto] if defecto is not None else []
    if referencia:
        con_clave = df[referencia].dropna(how='all')
        n = int(con_clave.duplicated().sum())
        resultado = f'Sí, {n}' if n else 'No'
    else:
        resultado = '—'
    duplicados = format_html(
        '<dt class="col-sm-4">Registros duplicados</dt><dd class="col-sm-8">{} '
        '<button type="button" class="btn btn-outline-primary btn-sm py-0 ms-2" id="btnReferencia" '
        'data-bs-toggle="modal" data-bs-target="#modalReferencia" data-columnas="{}" data-actual="{}">'
        'Escoger columna de referencia</button></dd>',
        resultado, json.dumps([str(c) for c in df.columns], ensure_ascii=False),
        json.dumps([str(c) for c in referencia], ensure_ascii=False))
    return HttpResponse(format_html(
        '<dl class="row small mb-3">'
        '<dt class="col-sm-4">Archivo</dt><dd class="col-sm-8">{}</dd>'
        '<dt class="col-sm-4">Leído con</dt><dd class="col-sm-8">{}</dd>'
        '<dt class="col-sm-4">Dimensiones</dt><dd class="col-sm-8">{} filas × {} columnas</dd>'
        '<dt class="col-sm-4">Total de registros</dt><dd class="col-sm-8">{}</dd>'
        '<dt class="col-sm-4">Registros con al menos un valor nulo</dt><dd class="col-sm-8">{}</dd>'
        '{}'
        '</dl>'
        '<div class="table-responsive"><table class="table table-sm table-striped mb-0">'
        '<thead><tr><th>Columna</th><th>Tipo de dato</th></tr></thead><tbody>{}</tbody></table></div>',
        nombre, meta.get('funcion', ''), filas, columnas, filas, con_nulos, duplicados, tipos))

def descargar_df_pob(request, nombre):
    ruta = modulo1_preparacion.ruta_export_segura(nombre)
    if not ruta:
        raise Http404('Archivo no encontrado')
    return FileResponse(open(ruta, 'rb'), as_attachment=True, filename=nombre, content_type='text/csv')

def _tabla_descriptiva(request):
    """Work table of 1. Preparación for the active file (cleaning and top-bar filters applied, only the
    chosen columns), its statistical types and the saved 2. Descriptiva results."""
    df, ctx = _contexto_base(request)
    activo = ctx['dataset_activo']
    columnas = _columnas_tabla_trabajo(request, activo, df)
    tipos = (request.session.get('registros_modulo1', {}).get(activo) or {}).get('tipos', {})
    estado = request.session.get('descriptiva_modulo2', {}).get(activo) or descriptiva.estado_vacio()
    return (df[columnas] if columnas else None), activo, tipos, estado, ctx

# Submenu pages of 2. Descriptiva: page -> URL name (template unidad2_<page>.html, fragment
# includes/descriptiva_<page>.html) and the section where an unknown action's error is shown.
PAGINAS_DESCRIPTIVA = {'frecuencias': ('modulo2_frecuencias', 'absoluta'), 'medidas': ('modulo2_medidas', 'central'),
                       'grupos': ('modulo2_grupos', 'grupos')}
# Page of a section, for requests that do not say which page sent them (any other section is in Medidas)
PAGINA_DE_SECCION = {'absoluta': 'frecuencias', 'relativa': 'frecuencias', 'grupos': 'grupos'}

def _columnas_descriptiva(df):
    return [{'nombre': c, 'tipo': descriptiva.tipo_columna(df[c])} for c in df.columns]

def _contexto_resultados(df, tipos, estado):
    """Context of a submenu page's result sections (also rendered alone after each in-place action)."""
    return {'columnas': _columnas_descriptiva(df), 'numericas': descriptiva.columnas_numericas(df, tipos),
            'agrupables': descriptiva.columnas_agrupacion(df, tipos), **descriptiva.resultados(estado, df, tipos)}

def vista_unidad2(request):
    """2. Descriptiva main page: the file and its work table (edited globally in 1. Preparación)."""
    df, activo, _tipos, _estado, ctx = _tabla_descriptiva(request)
    if ctx['dataset_activo'] is None: return redirect('dashboard')
    tablas = request.session.get('tabla_modulo1', {})
    ctx['archivos_preparados'] = [d for d in ctx['datasets_disponibles'] if (tablas.get(d) or {}).get('columnas')]
    if df is not None:
        vista = df.head((tablas.get(activo) or {}).get('top', 5))
        ctx.update(columnas=_columnas_descriptiva(df), n=len(df),
                   filas=vista.astype(object).where(vista.notna(), '').values.tolist())
    return render(request, 'analisis/unidad2.html', ctx)

def _vista_pagina_descriptiva(request, pagina):
    df, _activo, tipos, estado, ctx = _tabla_descriptiva(request)
    if ctx['dataset_activo'] is None: return redirect('dashboard')
    if df is not None:
        ctx.update(_contexto_resultados(df, tipos, estado), n=len(df))
    return render(request, f'analisis/unidad2_{pagina}.html', ctx)

def vista_unidad2_frecuencias(request):
    return _vista_pagina_descriptiva(request, 'frecuencias')

def vista_unidad2_medidas(request):
    return _vista_pagina_descriptiva(request, 'medidas')

def vista_unidad2_grupos(request):
    return _vista_pagina_descriptiva(request, 'grupos')

def informe_unidad2(request):
    """Exportar Informe: every result worked in 2. Descriptiva for the active file, recalculated on its
    current work table, in one printable page (the browser's print dialog saves it as PDF)."""
    df, _activo, tipos, estado, ctx = _tabla_descriptiva(request)
    if ctx['dataset_activo'] is None: return redirect('dashboard')
    if df is None: return redirect('modulo2')
    resultados = descriptiva.resultados(estado, df, tipos)
    # each section shown gets the next number (1, 2, 3...), in report order
    mostradas = [s for s in ('absolutas', 'tendencia', 'dispersion', 'cv', 'grupos') if resultados.get(s)]
    ctx.update(resultados, n=len(df), columnas=list(df.columns), fecha=timezone.localtime(),
               hay_resultados=any(resultados.values()),
               orden={s: i for i, s in enumerate(mostradas, start=1)})
    return render(request, 'analisis/unidad2_informe.html', ctx)

@require_POST
def calcular_unidad2(request):
    """One 2. Descriptiva action (calculate or remove a result), kept per file. A fetch request gets the
    result sections of the sending page ('pagina') back to swap in place, so the page never reloads or
    scrolls; otherwise it goes back to that page (never to an anchor)."""
    df, activo, tipos, estado, _ctx = _tabla_descriptiva(request)
    en_lugar = request.headers.get('X-Requested-With') == 'fetch'
    accion, columna = request.POST.get('accion', ''), request.POST.get('columna', '')
    # second column of the action: frequency type, central measure or numeric column of Comparar grupos
    opcion = request.POST.get('tipo') or request.POST.get('medida') or request.POST.get('numerica', '')
    pagina = request.POST.get('pagina', '')
    if pagina not in PAGINAS_DESCRIPTIVA:
        pagina = PAGINA_DE_SECCION.get(descriptiva.SECCIONES.get(accion), 'medidas')
    url_pagina, seccion_defecto = PAGINAS_DESCRIPTIVA[pagina]
    if df is None:
        if en_lugar:
            return HttpResponse('Armá la tabla de trabajo en 1. Preparación.', status=409)
        messages.error(request, 'Armá la tabla de trabajo en 1. Preparación.')
        return redirect(url_pagina)
    error = None
    try:
        descriptiva.registrar(estado, df, tipos, accion, columna, opcion)
    except ValueError as e:
        error = {'seccion': descriptiva.SECCIONES.get(accion, seccion_defecto), 'texto': str(e)}
    else:
        guardados = request.session.get('descriptiva_modulo2', {})
        guardados[activo] = estado
        request.session['descriptiva_modulo2'] = guardados
    if not en_lugar:
        if error:
            messages.error(request, error['texto'])
        return redirect(url_pagina)
    return render(request, f'analisis/includes/descriptiva_{pagina}.html',
                  {**_contexto_resultados(df, tipos, estado), 'error': error,
                   'elegida': {'seccion': descriptiva.SECCIONES.get(accion), 'columna': columna, 'opcion': opcion}})

def vista_comparar(request):
    _, ctx = _contexto_base(request)
    disponibles = ctx['datasets_disponibles']
    ds_a = request.GET.get('ds_a', disponibles[0] if len(disponibles) > 0 else '')
    ds_b = request.GET.get('ds_b', disponibles[1] if len(disponibles) > 1 else ds_a)

    edad_min_raw = request.GET.get('edad_min', '')
    edad_max_raw = request.GET.get('edad_max', '')
    sexo_sel = request.GET.get('sexo', 'AMBOS')
    metrica_graf = request.GET.get('metrica_graf', 'tramos_edad')
    tipo_graf = request.GET.get('tipo_graf', 'bar')

    filtros_comp = {
        'edad_min': int(edad_min_raw) if edad_min_raw.isdigit() else None,
        'edad_max': int(edad_max_raw) if edad_max_raw.isdigit() else None,
        'sexo': sexo_sel,
    }

    comp = comparar_datasets(ds_a, ds_b, filtros_comp) if ds_a and ds_b else None

    ctx.update({
        'ds_a': ds_a,
        'ds_b': ds_b,
        'edad_min_sel': edad_min_raw if edad_min_raw else (comp['edad_min_global'] if comp else 18),
        'edad_max_sel': edad_max_raw if edad_max_raw else (comp['edad_max_global'] if comp else 90),
        'sexo_sel': sexo_sel,
        'metrica_graf': metrica_graf,
        'tipo_graf': tipo_graf,
        'comp': comp,
    })
    return render(request, 'analisis/comparar.html', ctx)

def vista_bienvenida(request):
    _, ctx = _contexto_base(request)
    return render(request, 'analisis/bienvenida.html', ctx)