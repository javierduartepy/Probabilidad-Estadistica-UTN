from django.shortcuts import render, redirect
from django.contrib import messages
from urllib.parse import urlencode
from django.http import FileResponse, Http404, HttpResponse
from django.utils.html import format_html, format_html_join
from django.views.decorators.http import require_POST
from .services.data_loader import guardar_dataset, eliminar_dataset as borrar_dataset, obtener_df_filtrado, leer_archivo_con_meta, dataset_activo, listar_datasets, EXTENSIONES
from .services import modulo1_preparacion
import funciones as fn
from .services.unidad2_descriptiva import procesar_unidad2
from .services.unidad3_combinatoria import procesar_unidad3
from .services.unidad4_bayes import procesar_unidad4
from .services.unidad5_discretas import procesar_unidad5
from .services.unidad6_tcl import procesar_unidad6
from .services.unidad7_inferencia import procesar_unidad7
from .services.comparador import comparar_datasets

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

def dashboard(request):
    df, ctx = _contexto_base(request)
    if df is not None:
        ctx['filas'], ctx['columnas'] = df.shape
        ctx['preview'] = df.head(10).to_html(classes='table table-sm table-striped table-hover', index=False)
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
    roles = _roles_completos(request, activo, df)
    if request.method == 'POST':
        if not roles:
            messages.error(request, 'Asigná los seis roles (X, W, G, O, B y U) en «Parametrizar» antes de preparar df_pob.')
            return redirect('modulo1')
        config = modulo1_preparacion.config_desde_post(request.POST, columnas=list(df.columns))
        config['roles'] = roles  # roles come from the 'Asignar roles' modal, never from this form
        configs[activo] = config
        request.session['config_modulo1'] = configs
        resultado = modulo1_preparacion.procesar_modulo1(df, meta, activo, config, exportar=True)
        if 'error' not in resultado:
            messages.success(request, f"df_pob preparada ({resultado['n_final']} filas) y exportada a "
                                      f"{resultado['export']['ruta']}.")
        return redirect('modulo1')

    config = configs.get(activo)
    config = dict(config, roles=roles) if config and roles else None
    ctx['data'] = modulo1_preparacion.procesar_modulo1(df, meta, activo, config)
    ctx['roles_completos'] = roles
    reglas = request.session.get('reglas_modulo1', {}).get(activo) or modulo1_preparacion.reglas_vacias()
    ctx['reglas'] = reglas
    ctx['reglas_texto'] = {'rangos': [modulo1_preparacion.texto_rango(r) for r in reglas['rangos']],
                           'cruces': [modulo1_preparacion.texto_cruce(r) for r in reglas['cruces']]}
    ctx['guia'] = modulo1_preparacion.inspeccion_guia(df, reglas)
    ctx['operadores'] = list(fn.OPERADORES)
    ctx.update(_tabla_armada(request, df, activo))
    ctx.update(_roles_asignados(request, activo, ctx.get('tabla_columnas', [])))
    return render(request, 'analisis/modulo1.html', ctx)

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

def _roles_completos(request, activo, df):
    """{role: column} when the six roles are assigned to work-table columns, else None."""
    columnas = _columnas_tabla_trabajo(request, activo, df)
    guardados = request.session.get('roles_modulo1', {}).get(activo) or {}
    roles = {r['rol']: guardados.get(r['rol'], '') for r in ROLES_TABLA}
    return roles if all(c in columnas for c in roles.values()) else None

def _columnas_tabla_trabajo(request, activo, df):
    """Current work-table columns of the active file (same filter as _tabla_armada)."""
    if df is None:
        return []
    sel = request.session.get('tabla_modulo1', {}).get(activo) or {'columnas': []}
    return [c for c in sel['columnas'] if c in df.columns]

@require_POST
def asignar_roles_modulo1(request):
    activo, _ = dataset_activo(request)
    df, _meta = leer_archivo_con_meta(activo)
    columnas = _columnas_tabla_trabajo(request, activo, df)
    if not columnas:
        messages.error(request, 'Primero armá tu tabla de trabajo.')
        return redirect('modulo1')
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
    return redirect('modulo1')

@require_POST
def reglas_modulo1(request):
    """Save the inspection rules (ID column, ranges, cross-variable rules) of the active file."""
    activo, _ = dataset_activo(request)
    df, _meta = leer_archivo_con_meta(activo)
    if df is None:
        messages.error(request, 'No hay un archivo en uso.')
        return redirect('modulo1')
    reglas, errores = modulo1_preparacion.reglas_desde_post(request.POST, list(df.columns))
    if errores:
        messages.error(request, 'No se guardaron las reglas: ' + ' '.join(errores))
    else:
        todas = request.session.get('reglas_modulo1', {})
        todas[activo] = reglas
        request.session['reglas_modulo1'] = todas
        messages.success(request, 'Reglas de inspección guardadas.')
    return redirect('modulo1')

@require_POST
def eliminar_reglas_modulo1(request):
    activo, _ = dataset_activo(request)
    todas = request.session.get('reglas_modulo1', {})
    if todas.pop(activo, None) is not None:
        request.session['reglas_modulo1'] = todas
        messages.success(request, 'Reglas de inspección eliminadas.')
    return redirect('modulo1')

@require_POST
def eliminar_roles_modulo1(request):
    activo, _ = dataset_activo(request)
    roles = request.session.get('roles_modulo1', {})
    if roles.pop(activo, None) is not None:
        request.session['roles_modulo1'] = roles
        messages.success(request, 'Roles eliminados.')
    return redirect('modulo1')

def _tabla_armada(request, df, activo):
    """Columns/top chosen in the 'Armar tabla' modal for the active file, and the resulting table."""
    sel = request.session.get('tabla_modulo1', {}).get(activo) or {'columnas': [], 'top': 5}
    ctx = {'tabla_sel': sel}
    cols = [c for c in sel['columnas'] if c in df.columns]
    if cols:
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
        ctx['tabla_filas'] = vista.astype(object).where(vista.notna(), '').values.tolist()
        ctx['tabla_info'] = {'total': total, 'total_archivo': len(df), 'columnas': len(cols),
                             'desde': desde + 1 if total else 0,
                             'hasta': desde + len(vista), 'pagina': pagina, 'paginas': paginas,
                             'numeros': _numeros_pagina(pagina, paginas)}
    return ctx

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
        tablas[activo] = {'columnas': columnas, 'top': top}
        request.session['tabla_modulo1'] = tablas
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
    """HTML fragment for the 'Dimensiones' modal: the original file's shape and dtypes."""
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
    return HttpResponse(format_html(
        '<dl class="row small mb-3">'
        '<dt class="col-sm-4">Archivo</dt><dd class="col-sm-8">{}</dd>'
        '<dt class="col-sm-4">Leído con</dt><dd class="col-sm-8">{}</dd>'
        '<dt class="col-sm-4">Dimensiones</dt><dd class="col-sm-8">{} filas × {} columnas</dd>'
        '</dl>'
        '<div class="table-responsive"><table class="table table-sm table-striped mb-0">'
        '<thead><tr><th>Columna</th><th>Tipo de dato</th></tr></thead><tbody>{}</tbody></table></div>',
        nombre, meta.get('funcion', ''), filas, columnas, tipos))

def descargar_df_pob(request, nombre):
    ruta = modulo1_preparacion.ruta_export_segura(nombre)
    if not ruta:
        raise Http404('Archivo no encontrado')
    return FileResponse(open(ruta, 'rb'), as_attachment=True, filename=nombre, content_type='text/csv')

def vista_unidad2(request):
    df, ctx = _contexto_base(request)
    if df is None or len(df) == 0: return redirect('dashboard')
    ctx['data'] = procesar_unidad2(df, request.GET.get('col_num'), request.GET.get('col_cat'))
    return render(request, 'analisis/unidad2.html', ctx)

def vista_unidad3(request):
    df, ctx = _contexto_base(request)
    if df is None or len(df) == 0: return redirect('dashboard')
    ctx['data'] = procesar_unidad3(df, int(request.GET.get('n', 10)), int(request.GET.get('r', 3)))
    return render(request, 'analisis/unidad3.html', ctx)

def vista_unidad4(request):
    df, ctx = _contexto_base(request)
    if df is None or len(df) == 0: return redirect('dashboard')
    ctx['data'] = procesar_unidad4(df, request.GET.get('target'))
    return render(request, 'analisis/unidad4.html', ctx)

def vista_unidad5(request):
    df, ctx = _contexto_base(request)
    if df is None or len(df) == 0: return redirect('dashboard')
    ctx['data'] = procesar_unidad5(df, int(request.GET.get('n_ensayos', 10)))
    return render(request, 'analisis/unidad5.html', ctx)

def vista_unidad6(request):
    df, ctx = _contexto_base(request)
    if df is None or len(df) == 0: return redirect('dashboard')
    ctx['data'] = procesar_unidad6(df, request.GET.get('col_num'))
    return render(request, 'analisis/unidad6.html', ctx)

def vista_unidad7(request):
    df, ctx = _contexto_base(request)
    if df is None or len(df) == 0: return redirect('dashboard')
    ctx['data'] = procesar_unidad7(df, request.GET.get('col_num'))
    return render(request, 'analisis/unidad7.html', ctx)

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