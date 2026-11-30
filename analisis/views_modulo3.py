"""3. Conteo y Probabilidad: main page (work table, events A and B, seed), three submenu pages with
in-place actions and the printable report. Everything runs on the work table of 1. Preparación that
2. Descriptiva uses (_tabla_descriptiva)."""
import copy

from django.contrib import messages
from django.http import HttpResponse
from django.shortcuts import render, redirect
from django.utils import timezone
from django.views.decorators.http import require_POST

from .services import unidad3_probabilidad as prob
from .services.unidad2_descriptiva import tipo_columna
from .views import _tabla_descriptiva

CLAVE_SESION = 'probabilidad_modulo3'
# Submenu pages: page -> (URL name, title, description)
PAGINAS = {
    'descriptiva': ('modulo3_descriptiva', 'Descriptiva complementaria',
                    'Proporciones, frecuencias acumuladas, tablas por clases, medidas de posición y dispersión, '
                    'diferencias entre grupos y tablas de contingencia. Cada gráfico se genera con su botón.'),
    'eventos': ('modulo3_eventos', 'Eventos y contingencia',
                'Probabilidades de los eventos A y B como conjuntos, tablas de contingencia y probabilidades '
                'condicionales. Los eventos se definen en la página principal.'),
    'conteo': ('modulo3_conteo', 'Conteo y simulación',
               'Combinaciones sin reposición y simulación con reposición. La simulación usa la semilla de la '
               'página principal.'),
}
SIN_TABLA = 'Armá la tabla de trabajo en 1. Preparación.'
GUARDADO = {'evento': 'Eventos A y B guardados.', 'semilla': 'Semilla guardada.'}


def _estado(request, activo):
    return copy.deepcopy(request.session.get(CLAVE_SESION, {}).get(activo) or prob.estado_vacio())


def _guardar(request, activo, estado):
    guardados = request.session.get(CLAVE_SESION, {})
    guardados[activo] = estado
    request.session[CLAVE_SESION] = guardados


def _columnas(df):
    return [{'nombre': c, 'tipo': tipo_columna(df[c])} for c in df.columns]


def vista_modulo3(request):
    """Main page: the work table, the events A and B, the seed and Exportar Informe."""
    df, activo, tipos, _descriptiva, ctx = _tabla_descriptiva(request)
    if ctx['dataset_activo'] is None:
        return redirect('dashboard')
    ctx['titulo'] = '3. Conteo y Probabilidad'
    if df is not None:
        top = (request.session.get('tabla_modulo1', {}).get(activo) or {}).get('top', 5)
        vista = df.head(top)
        ctx.update(prob.contexto_eventos(_estado(request, activo), df, tipos), columnas=_columnas(df), n=len(df),
                   filas=vista.astype(object).where(vista.notna(), '').values.tolist())
    return render(request, 'analisis/unidad3.html', ctx)


def _contexto_pagina(pagina, estado, df, tipos, error=None, elegida=None):
    return {'pagina': pagina, 'secciones': prob.secciones(pagina, estado, df, tipos, error, elegida)}


def _vista_pagina(request, pagina):
    df, activo, tipos, _descriptiva, ctx = _tabla_descriptiva(request)
    if ctx['dataset_activo'] is None:
        return redirect('dashboard')
    _url, titulo, descripcion = PAGINAS[pagina]
    ctx.update(titulo=titulo, descripcion=descripcion)
    if df is not None:
        ctx.update(_contexto_pagina(pagina, _estado(request, activo), df, tipos), columnas=_columnas(df), n=len(df))
    return render(request, 'analisis/unidad3_pagina.html', ctx)


def vista_modulo3_descriptiva(request):
    return _vista_pagina(request, 'descriptiva')


def vista_modulo3_eventos(request):
    return _vista_pagina(request, 'eventos')


def vista_modulo3_conteo(request):
    return _vista_pagina(request, 'conteo')


@require_POST
def calcular_modulo3(request):
    """One module 3 action, kept per file: define events, the seed, calculate, request a chart or Limpiar.
    A fetch request from a submenu page gets that page's sections back to swap in place; otherwise it goes
    back to the page that sent it."""
    df, activo, tipos, _descriptiva, _ctx = _tabla_descriptiva(request)
    en_lugar = request.headers.get('X-Requested-With') == 'fetch'
    seccion = prob.seccion_de(request.POST)
    pagina = request.POST.get('pagina', '')
    if pagina not in PAGINAS and pagina != 'principal':
        pagina = prob.PAGINA_DE_ACCION.get(seccion, 'principal')
    url = 'modulo3' if pagina == 'principal' else PAGINAS[pagina][0]
    if df is None:
        if en_lugar:
            return HttpResponse(SIN_TABLA, status=409)
        messages.error(request, SIN_TABLA)
        return redirect(url)
    estado = _estado(request, activo)
    error = None
    try:
        prob.registrar(estado, df, tipos, request.POST)
    except ValueError as e:
        error = {'seccion': seccion, 'texto': str(e)}
    else:
        _guardar(request, activo, estado)
    if not en_lugar or pagina == 'principal':
        if error:
            messages.error(request, error['texto'])
        elif request.POST.get('accion') in GUARDADO:
            messages.success(request, GUARDADO[request.POST['accion']])
        return redirect(url)
    elegida = {'accion': seccion, 'columna': request.POST.get('columna', ''), 'opcion': request.POST.get('opcion', '')}
    return render(request, 'analisis/includes/modulo3_secciones.html',
                  _contexto_pagina(pagina, estado, df, tipos, error, elegida))


def informe_modulo3(request):
    """Exportar Informe: every module 3 result and every requested chart, recalculated on the current work
    table, in one printable page (the browser's print dialog saves it as PDF)."""
    df, activo, tipos, _descriptiva, ctx = _tabla_descriptiva(request)
    if ctx['dataset_activo'] is None:
        return redirect('dashboard')
    if df is None:
        return redirect('modulo3')
    estado = _estado(request, activo)
    secciones = prob.informe(estado, df, tipos)
    ctx.update(prob.contexto_eventos(estado, df, tipos), secciones=secciones, hay_resultados=bool(secciones),
               n=len(df), columnas=list(df.columns), fecha=timezone.localtime())
    return render(request, 'analisis/unidad3_informe.html', ctx)
