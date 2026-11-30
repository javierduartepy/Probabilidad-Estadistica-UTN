"""5. Variables Aleatorias Discretas y Modelos de Probabilidad: main page (definition, work table, Exportar Informe),
three submenu pages with their result sections and in-place actions (no definition card: they link to the main page
while it is missing), and the printable report. Everything runs on the work table of 1. Preparación that modules
2 to 4 use (_tabla_descriptiva). The event B and the seed are the ones saved by 3. Conteo y Probabilidad (its
session state and helpers, shared with 4. Probabilidad y Teorema de Bayes); the unit column and the requests are
this module's."""
import copy

from django.contrib import messages
from django.http import HttpResponse
from django.shortcuts import render, redirect
from django.utils import timezone
from django.views.decorators.http import require_POST

from .services import unidad5_modelos as modelos5
from .services.unidad2_descriptiva import tipo_columna
from .views import _tabla_descriptiva
from .views_modulo3 import _estado as _estado3, _guardar as _guardar3

CLAVE_SESION = 'modelos_modulo5'
TITULO = modelos5.TITULO
# Submenu pages: page -> (URL name, title, description)
PAGINAS = {
    'empirica': ('modulo5_empirica', 'Variable aleatoria empírica',
                 'Y = cantidad de casos con B en una unidad elegida al azar: función de probabilidad p(y), función '
                 'de distribución F(y), esperanza y varianza.'),
    'modelos': ('modulo5_modelos', 'Binomial e hipergeométrica',
                'Cantidad de casos con B en n extracciones: binomial con reposición, hipergeométrica sin reposición, '
                'regla del 5 % y población pequeña con la corrección por población finita.'),
    'poisson': ('modulo5_poisson', 'Poisson y simulación',
                'Ajuste de Poisson a Y, aproximación de la binomial por Poisson y simulación con la semilla '
                'compartida con 3. Conteo y Probabilidad.'),
}
SIN_TABLA = 'Armá la tabla de trabajo en 1. Preparación.'
GUARDADO = 'Definición guardada: evento B, unidad de conteo y semilla.'


def _estado5(request, activo):
    return modelos5.normalizar(copy.deepcopy(request.session.get(CLAVE_SESION, {}).get(activo)))


def _guardar5(request, activo, estado):
    guardados = request.session.get(CLAVE_SESION, {})
    guardados[activo] = estado
    request.session[CLAVE_SESION] = guardados


def _columnas(df):
    return [{'nombre': c, 'tipo': tipo_columna(df[c])} for c in df.columns]


def _contexto_zona(pagina, estado3, estado5, df, tipos, error=None, elegida=None):
    """The definition card on the main page or the result sections of a submenu page (also rendered alone
    after a fetch)."""
    return {'pagina': pagina, **modelos5.contexto_definicion(estado3, estado5, df, tipos),
            'definicion_error': error['texto'] if error and error['seccion'] == 'definicion' else '',
            'secciones': (modelos5.secciones(pagina, estado3, estado5, df, tipos, error, elegida)
                          if pagina in PAGINAS else [])}


def vista_modulo5(request):
    """Main page: the definition, the work table and Exportar Informe."""
    df, activo, tipos, _descriptiva, ctx = _tabla_descriptiva(request)
    if ctx['dataset_activo'] is None:
        return redirect('dashboard')
    ctx['titulo'] = TITULO
    if df is not None:
        top = (request.session.get('tabla_modulo1', {}).get(activo) or {}).get('top', 5)
        vista = df.head(top)
        ctx.update(_contexto_zona('principal', _estado3(request, activo), _estado5(request, activo), df, tipos),
                   columnas=_columnas(df), n=len(df),
                   filas=vista.astype(object).where(vista.notna(), '').values.tolist())
    return render(request, 'analisis/unidad5.html', ctx)


def _vista_pagina(request, pagina):
    df, activo, tipos, _descriptiva, ctx = _tabla_descriptiva(request)
    if ctx['dataset_activo'] is None:
        return redirect('dashboard')
    _url, titulo, descripcion = PAGINAS[pagina]
    ctx.update(titulo=titulo, descripcion=descripcion)
    if df is not None:
        ctx.update(_contexto_zona(pagina, _estado3(request, activo), _estado5(request, activo), df, tipos),
                   columnas=_columnas(df), n=len(df))
    return render(request, 'analisis/unidad5_pagina.html', ctx)


def vista_modulo5_empirica(request):
    return _vista_pagina(request, 'empirica')


def vista_modulo5_modelos(request):
    return _vista_pagina(request, 'modelos')


def vista_modulo5_poisson(request):
    return _vista_pagina(request, 'poisson')


@require_POST
def calcular_modulo5(request):
    """One module 5 action, kept per file: define B, the unit column and the seed, calculate, request a chart or
    Limpiar. A fetch request gets the sending page's zone (definition card or sections) back to swap in place;
    otherwise it goes back to the page that sent it. The definition belongs to the main page only, wherever it is
    sent from. An error leaves both saved states unchanged."""
    df, activo, tipos, _descriptiva, _ctx = _tabla_descriptiva(request)
    en_lugar = request.headers.get('X-Requested-With') == 'fetch'
    seccion = modelos5.seccion_de(request.POST)
    pagina = request.POST.get('pagina', '')
    if request.POST.get('accion') == 'definir':
        pagina = 'principal'
    elif pagina not in PAGINAS and pagina != 'principal':
        pagina = modelos5.PAGINA_DE_ACCION.get(seccion, 'principal')
    url = 'modulo5' if pagina == 'principal' else PAGINAS[pagina][0]
    if df is None:
        if en_lugar:
            return HttpResponse(SIN_TABLA, status=409)
        messages.error(request, SIN_TABLA)
        return redirect(url)
    estado3, estado5 = _estado3(request, activo), _estado5(request, activo)
    error = None
    try:
        modelos5.registrar(estado3, estado5, df, tipos, request.POST)
    except ValueError as e:
        error = {'seccion': seccion, 'texto': str(e)}
    else:
        if request.POST.get('accion') == 'definir':
            _guardar3(request, activo, estado3)
        _guardar5(request, activo, estado5)
    if not en_lugar:
        if error:
            messages.error(request, error['texto'])
        elif request.POST.get('accion') == 'definir':
            messages.success(request, GUARDADO)
        return redirect(url)
    elegida = {'accion': seccion, 'opcion': request.POST.get('opcion', '')}
    return render(request, 'analisis/includes/modulo5_zona.html',
                  _contexto_zona(pagina, estado3, estado5, df, tipos, error, elegida))


def informe_modulo5(request):
    """Exportar Informe: the definition, every module 5 result and every requested chart, recalculated on the
    current work table, in one printable page (the browser's print dialog saves it as PDF)."""
    df, activo, tipos, _descriptiva, ctx = _tabla_descriptiva(request)
    if ctx['dataset_activo'] is None:
        return redirect('dashboard')
    if df is None:
        return redirect('modulo5')
    estado3, estado5 = _estado3(request, activo), _estado5(request, activo)
    secciones = modelos5.informe(estado3, estado5, df, tipos)
    ctx.update(modelos5.contexto_definicion(estado3, estado5, df, tipos), secciones=secciones,
               hay_resultados=bool(secciones), n=len(df), columnas=list(df.columns), fecha=timezone.localtime())
    return render(request, 'analisis/unidad5_informe.html', ctx)
