"""4. Probabilidad y Teorema de Bayes: main page (definition, work table, Exportar Informe), two submenu pages
with their result sections and in-place actions (no definition card: they link to the main page while it is
missing), and the printable report. Everything runs on the
work table of 1. Preparación that modules 2 and 3 use (_tabla_descriptiva). The event B is the one saved by
3. Conteo y Probabilidad (its session state and helpers); the partition and the requests are this module's."""
import copy

from django.contrib import messages
from django.http import HttpResponse
from django.shortcuts import render, redirect
from django.utils import timezone
from django.views.decorators.http import require_POST

from .services import unidad4_probabilidad as bayes4
from .services.unidad2_descriptiva import tipo_columna
from .views import _tabla_descriptiva
from .views_modulo3 import _estado as _estado3, _guardar as _guardar3

CLAVE_SESION = 'bayes_modulo4'
TITULO = '4. Probabilidad y Teorema de Bayes'
# Submenu pages: page -> (URL name, title, description)
PAGINAS = {
    'particion': ('modulo4_particion', 'Partición y árbol',
                  'Categorías E₁ … Eₖ de la columna de partición, verificación de que son mutuamente excluyentes y '
                  'exhaustivas, probabilidades a priori P(Eᵢ), verosimilitudes P(B | Eᵢ) y diagrama de árbol.'),
    'bayes': ('modulo4_bayes', 'Probabilidad total y Bayes',
              'Probabilidad total de B término a término, comparada con el cálculo directo, y probabilidades a '
              'posteriori P(Eᵢ | B) con el teorema de Bayes.'),
}
SIN_TABLA = 'Armá la tabla de trabajo en 1. Preparación.'
GUARDADO = 'Definición guardada: evento B y partición.'


def _estado4(request, activo):
    return bayes4.normalizar(copy.deepcopy(request.session.get(CLAVE_SESION, {}).get(activo)))


def _guardar4(request, activo, estado):
    guardados = request.session.get(CLAVE_SESION, {})
    guardados[activo] = estado
    request.session[CLAVE_SESION] = guardados


def _columnas(df):
    return [{'nombre': c, 'tipo': tipo_columna(df[c])} for c in df.columns]


def _contexto_zona(pagina, estado3, estado4, df, tipos, error=None):
    """The definition card on the main page or the result sections of a submenu page (also rendered alone
    after a fetch)."""
    return {'pagina': pagina, **bayes4.contexto_definicion(estado3, estado4, df, tipos),
            'definicion_error': error['texto'] if error and error['seccion'] == 'definicion' else '',
            'secciones': bayes4.secciones(pagina, estado3, estado4, df, tipos, error) if pagina in PAGINAS else []}


def vista_modulo4(request):
    """Main page: the definition, the work table and Exportar Informe."""
    df, activo, tipos, _descriptiva, ctx = _tabla_descriptiva(request)
    if ctx['dataset_activo'] is None:
        return redirect('dashboard')
    ctx['titulo'] = TITULO
    if df is not None:
        top = (request.session.get('tabla_modulo1', {}).get(activo) or {}).get('top', 5)
        vista = df.head(top)
        ctx.update(_contexto_zona('principal', _estado3(request, activo), _estado4(request, activo), df, tipos),
                   columnas=_columnas(df), n=len(df),
                   filas=vista.astype(object).where(vista.notna(), '').values.tolist())
    return render(request, 'analisis/unidad4.html', ctx)


def _vista_pagina(request, pagina):
    df, activo, tipos, _descriptiva, ctx = _tabla_descriptiva(request)
    if ctx['dataset_activo'] is None:
        return redirect('dashboard')
    _url, titulo, descripcion = PAGINAS[pagina]
    ctx.update(titulo=titulo, descripcion=descripcion)
    if df is not None:
        ctx.update(_contexto_zona(pagina, _estado3(request, activo), _estado4(request, activo), df, tipos),
                   columnas=_columnas(df), n=len(df))
    return render(request, 'analisis/unidad4_pagina.html', ctx)


def vista_modulo4_particion(request):
    return _vista_pagina(request, 'particion')


def vista_modulo4_bayes(request):
    return _vista_pagina(request, 'bayes')


@require_POST
def calcular_modulo4(request):
    """One module 4 action, kept per file: define B and the partition, calculate, request a chart or Limpiar.
    A fetch request gets the sending page's zone (definition card or sections) back to swap in place; otherwise it
    goes back to the page that sent it. The definition belongs to the main page only, wherever it is sent from.
    An error leaves both saved states unchanged."""
    df, activo, tipos, _descriptiva, _ctx = _tabla_descriptiva(request)
    en_lugar = request.headers.get('X-Requested-With') == 'fetch'
    seccion = bayes4.seccion_de(request.POST)
    pagina = request.POST.get('pagina', '')
    if request.POST.get('accion') == 'definir':
        pagina = 'principal'
    elif pagina not in PAGINAS and pagina != 'principal':
        pagina = bayes4.PAGINA_DE_ACCION.get(seccion, 'principal')
    url = 'modulo4' if pagina == 'principal' else PAGINAS[pagina][0]
    if df is None:
        if en_lugar:
            return HttpResponse(SIN_TABLA, status=409)
        messages.error(request, SIN_TABLA)
        return redirect(url)
    estado3, estado4 = _estado3(request, activo), _estado4(request, activo)
    error = None
    try:
        bayes4.registrar(estado3, estado4, df, tipos, request.POST)
    except ValueError as e:
        error = {'seccion': seccion, 'texto': str(e)}
    else:
        if request.POST.get('accion') == 'definir':
            _guardar3(request, activo, estado3)
        _guardar4(request, activo, estado4)
    if not en_lugar:
        if error:
            messages.error(request, error['texto'])
        elif request.POST.get('accion') == 'definir':
            messages.success(request, GUARDADO)
        return redirect(url)
    return render(request, 'analisis/includes/modulo4_zona.html',
                  _contexto_zona(pagina, estado3, estado4, df, tipos, error))


def informe_modulo4(request):
    """Exportar Informe: the definition, every module 4 result and every requested chart, recalculated on the
    current work table, in one printable page (the browser's print dialog saves it as PDF)."""
    df, activo, tipos, _descriptiva, ctx = _tabla_descriptiva(request)
    if ctx['dataset_activo'] is None:
        return redirect('dashboard')
    if df is None:
        return redirect('modulo4')
    estado3, estado4 = _estado3(request, activo), _estado4(request, activo)
    secciones = bayes4.informe(estado3, estado4, df, tipos)
    ctx.update(bayes4.contexto_definicion(estado3, estado4, df, tipos), secciones=secciones,
               hay_resultados=bool(secciones), n=len(df), columnas=list(df.columns), fecha=timezone.localtime())
    return render(request, 'analisis/unidad4_informe.html', ctx)
