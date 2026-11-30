"""5. Variables Aleatorias Discretas y Modelos de Probabilidad over the work table of 1. Preparación (the same one
modules 2 to 4 use).

Main page: the definition (event B and the seed, shared with 3. Conteo y Probabilidad and 4. Probabilidad y Teorema
de Bayes, and this module's unit column U), the work table and Exportar Informe. Submenu pages: Variable aleatoria
empírica, Binomial e hipergeométrica, Poisson y simulación; they show no definition card, only a notice with a link
to the main page while it is missing. Every expected value is computed here with pandas, math, numpy and scipy on
the same data read back from the file.
"""
import html as html_lib
import math
import os
import re
import shutil
import tempfile
from unittest import mock

import numpy as np
import pandas as pd
from django.contrib.messages import get_messages
from django.test import TestCase
from django.urls import resolve, reverse
from scipy import stats

from analisis import views, views_modulo5
from analisis.services import data_loader
from analisis.tests import df_ejemplo, textos_no_profesionales

TITULO = '5. Variables Aleatorias Discretas y Modelos de Probabilidad'
PRINCIPAL, EMPIRICA, MODELOS, POISSON = '/modulo-5/', '/modulo-5/empirica/', '/modulo-5/modelos/', '/modulo-5/poisson/'
INFORME, CALCULAR = '/modulo-5/informe/', '/modulo-5/calcular/'
IMAGEN = '<img class="img-fluid" src="data:image/png;base64,'
AVISO = f'Definí el evento B y la unidad de conteo en «{TITULO}» para calcular.'
AVISO_LINK = f'{AVISO} <a href="/modulo-5/">Ir a la definición</a>'
CALCULAR_BOTON = '<button class="btn btn-primary px-4" type="submit">Calcular</button>'
LIMPIAR = '<button class="btn btn-cancelar btn-sm" type="submit">Limpiar</button>'
SIMULACIONES = 10_000
# (page, URL, action, section id, chart button, option sent with the request)
CON_GRAFICO = (('empirica', EMPIRICA, 'empirica', 'secEmpirica', 'Gráfico de p(y) y F(y)', ''),
               ('modelos', MODELOS, 'binomial', 'secBinomial', 'Gráfico de la función de probabilidad', '10'),
               ('modelos', MODELOS, 'hipergeometrica', 'secHipergeometrica', 'Gráfico comparativo', '10'),
               ('modelos', MODELOS, 'poblacion', 'secPoblacionPequena', 'Gráfico comparativo', 'nivel'),
               ('poisson', POISSON, 'poisson', 'secPoisson', 'Gráfico empírica y Poisson', ''),
               ('poisson', POISSON, 'simulacion', 'secSimulacion', 'Gráfico simulación y modelos', '10'))
SIN_GRAFICO = (('empirica', EMPIRICA, 'esperanza', 'secEsperanza', ''),
               ('poisson', POISSON, 'aproximacion', 'secAproximacion', ''))
TODOS = [(p, a, o) for p, _u, a, _i, _b, o in CON_GRAFICO] + [(p, a, o) for p, _u, a, _i, o in SIN_GRAFICO]


def fila(*celdas):
    """A result-table row as the module renders it: first cell plain, the rest right-aligned."""
    return '<tr><td>{}</td>{}</tr>'.format(celdas[0], ''.join(f'<td class="text-end">{c}</td>' for c in celdas[1:]))


def p4(x):
    return f'{x:.4f}'


def pct(x):
    return f'{x * 100:.2f}%'


def pmf_comb(k, n, p):
    return math.comb(n, k) * p ** k * (1 - p) ** (n - k)


def tres_k(lam):
    """The three k of the Poisson approximation: below, at and above λ, one √λ apart."""
    c = math.floor(lam)
    s = max(1, round(math.sqrt(lam)))
    inicio = max(0, c - s)
    return [inicio, inicio + s, inicio + 2 * s]


def df_grande():
    """800 rows: 'zona' with one category above 300 cases and three between 50 and 300 (este is the largest);
    'canal' with none between 50 and 300."""
    zonas = ['oeste'] * 400 + ['este'] * 220 + ['sur'] * 120 + ['norte'] * 60
    return pd.DataFrame({'monto': [10.5 + (i * 7) % 113 for i in range(800)], 'zona': zonas,
                         'canal': ['tel' if i % 40 == 0 else 'web' for i in range(800)],
                         'compra': ['si' if i % 3 == 0 else 'no' for i in range(800)]})


class Modulo5Base(TestCase):
    archivo = 'ventas.csv'

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.ds_dir = os.path.join(self.tmp, 'datasets')
        os.makedirs(self.ds_dir)
        self._datos_iniciales().to_csv(os.path.join(self.ds_dir, self.archivo), index=False)
        self.patch = mock.patch.object(data_loader, 'DATASETS_DIR', self.ds_dir)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _datos_iniciales(self):
        return df_ejemplo()

    def _armar_tabla(self, columnas=('monto', 'items', 'tipo', 'nivel', 'fraude', 'sucursal')):
        self.client.post('/modulo-1/tabla/', {'columnas': list(columnas), 'top': '5'})

    def _pob(self):
        return pd.read_csv(os.path.join(self.ds_dir, self.archivo))

    def _post(self, **datos):
        return self.client.post(CALCULAR, datos)

    def _fetch(self, **datos):
        return html_lib.unescape(self.client.post(CALCULAR, datos, HTTP_X_REQUESTED_WITH='fetch').content.decode())

    def _definir(self, b=('fraude', 'si'), unidad='sucursal', semilla='12345', pagina='principal', fetch=False):
        datos = dict(pagina=pagina, accion='definir', b_columna=b[0], b_valor=b[1], unidad=unidad, semilla=semilla)
        return self._fetch(**datos) if fetch else self._post(**datos)

    def _evento3(self, b=('fraude', 'si'), a=('tipo', 'A')):
        return self.client.post('/modulo-3/calcular/', {'pagina': 'principal', 'accion': 'evento', 'b_columna': b[0],
                                                        'b_valor': b[1], 'a_columna': a[0], 'a_valor': a[1]})

    def _semilla3(self, semilla):
        return self.client.post('/modulo-3/calcular/', {'pagina': 'principal', 'accion': 'semilla',
                                                        'semilla': semilla})

    def _html(self, url=PRINCIPAL):
        return html_lib.unescape(self.client.get(url).content.decode())

    def _seccion(self, html, ident):
        inicio = html.index(f'id="{ident}"')
        return html[inicio:html.index(f'<!-- fin {ident} -->', inicio)]

    def _sec(self, url, ident):
        return self._seccion(self._html(url), ident)

    def _estado(self):
        return self.client.session.get('modelos_modulo5', {}).get(self.archivo)

    def _estado3(self):
        return self.client.session.get('probabilidad_modulo3', {}).get(self.archivo)

    def _esperado(self, unidad='sucursal', b=('fraude', 'si')):
        """B on every row, p = P(B) on the whole table and Y = cases with B per unit (rows with data in U)."""
        df = self._pob()
        es_b = df[b[0]].astype(str).str.strip().eq(b[1])
        con = df[df[unidad].notna()]
        y = es_b[con.index].groupby(con[unidad].astype(str).str.strip()).sum().astype(int)
        return {'df': df, 'es_b': es_b, 'N': len(df), 'K': int(es_b.sum()), 'p': float(es_b.mean()), 'y': y}


class Modulo5MenuYPrincipalTests(Modulo5Base):

    def _links_menu(self, html):
        menu = html[html.index('<ul class="nav flex-column">'):]
        menu = menu[:menu.index('</ul>')]
        return re.findall(r'<a class="([^"]*)" href="([^"]*)">([^<]*)</a>', menu)

    def test_menu_lateral_con_submenu(self):
        self._armar_tabla()
        esperado = [(PRINCIPAL, TITULO), (EMPIRICA, 'Variable aleatoria empírica'),
                    (MODELOS, 'Binomial e hipergeométrica'), (POISSON, 'Poisson y simulación')]
        for url, activo in esperado:
            links = self._links_menu(self._html(url))
            textos = [t for _c, _h, t in links]
            i = textos.index(TITULO)
            self.assertEqual([(h, t) for _c, h, t in links[i:i + 4]], esperado, url)
            for j in (1, 2, 3):
                self.assertIn('nav-sub', links[i + j][0].split())
            self.assertEqual([t for c, _h, t in links if 'active' in c.split()], [activo], url)
        self.assertNotIn('5. Modelos<', self._html())

    def test_modulo_anterior_eliminado(self):
        self.assertFalse(hasattr(views, 'vista_unidad5'))
        self.assertEqual(reverse('modulo5'), PRINCIPAL)
        self.assertIs(resolve(PRINCIPAL).func, views_modulo5.vista_modulo5)
        self.assertEqual([reverse(n) for n in ('modulo5_empirica', 'modulo5_modelos', 'modulo5_poisson',
                                               'informe_modulo5', 'calcular_modulo5')],
                         [EMPIRICA, MODELOS, POISSON, INFORME, CALCULAR])
        self._armar_tabla()
        html = self._html()
        for texto in ('Tabla Comparativa', 'chartDiscreta', 'Fenómeno analizado', 'new Chart'):
            self.assertNotIn(texto, html)

    def test_sin_tabla_de_trabajo_pide_armarla_en_preparacion(self):
        for url in (PRINCIPAL, EMPIRICA, MODELOS, POISSON):
            html = self._html(url)
            self.assertIn('Armá la tabla de trabajo en 1. Preparación', html, url)
            self.assertIn('href="/modulo-1/"', html, url)
            for ident in ('cardDefinicion', 'secEmpirica', 'secBinomial', 'secPoisson'):
                self.assertNotIn(f'id="{ident}"', html, url)
        r = self._post(pagina='poisson', accion='poisson')
        self.assertRedirects(r, POISSON, fetch_redirect_response=False)
        self.assertIsNone(self._estado())
        self.assertRedirects(self.client.get(INFORME), PRINCIPAL, fetch_redirect_response=False)

    def test_principal_usa_la_tabla_de_trabajo_y_exporta(self):
        self._armar_tabla(('monto', 'tipo', 'fraude', 'sucursal'))
        html = self._html()
        self.assertIn(f'<h2 class="h4 fw-normal mb-1">{TITULO}</h2>', html)
        self.assertIn('n = 31 registros · 4 atributos activos', html)
        tabla = self._seccion(html, 'cardTablaModulo5')
        cabecera = tabla[:tabla.index('</thead>')]
        self.assertEqual(re.findall(r'<th>([^<]*)', cabecera), ['monto', 'tipo', 'fraude', 'sucursal'])
        self.assertIn('<a class="btn btn-primary px-4" id="btnExportarInforme" href="/modulo-5/informe/" '
                      'target="_blank" rel="noopener">Exportar Informe</a>', html)
        for palabra in ('roles', ' rol ', 'rol:'):
            self.assertNotIn(palabra, html.lower())

    def test_definicion_solo_en_la_principal_con_selectores(self):
        self._armar_tabla()
        html = self._html(PRINCIPAL)
        self.assertEqual(html.count('id="cardDefinicion"'), 1)
        self.assertLess(html.index('id="cardDefinicion"'), html.index('id="cardTablaModulo5"'))
        card = self._seccion(html, 'cardDefinicion')
        for campo, opciones in (('b_columna', ['items', 'tipo', 'nivel', 'fraude', 'sucursal']),
                                ('unidad', ['tipo', 'nivel', 'fraude', 'sucursal'])):
            select = card[card.index(f'name="{campo}"'):]
            select = select[:select.index('</select>')]
            self.assertEqual(re.findall(r'<option value="([^"]*)"', select), opciones, campo)
        self.assertIn('name="semilla" value="12345"', card)
        self.assertIn('<button class="btn btn-primary px-4" type="submit">Guardar definición</button>', card)
        self.assertIn('Todavía falta definir el evento B y la unidad de conteo.', card)
        for url, ident in ((EMPIRICA, 'secEmpirica'), (MODELOS, 'secBinomial'), (POISSON, 'secPoisson')):
            html = self._html(url)
            self.assertNotIn('id="cardDefinicion"', html, url)
            self.assertNotIn('Guardar definición', html, url)
            self.assertNotIn('name="b_columna"', html, url)
            self.assertIn(f'id="{ident}"', html, url)

    def test_definir_guarda_b_unidad_y_semilla_y_lo_explica(self):
        self._armar_tabla()
        r = self._definir(semilla='2024')
        self.assertRedirects(r, PRINCIPAL, fetch_redirect_response=False)
        self.assertEqual(self._estado()['unidad'], 'sucursal')
        self.assertEqual(self._estado3()['evento'], {'b_columna': 'fraude', 'b_valor': 'si'})
        self.assertEqual(self._estado3()['semilla'], 2024)
        e = self._esperado()
        card = self._seccion(self._html(PRINCIPAL), 'cardDefinicion')
        self.assertIn('B: «fraude» es «si»', card)
        self.assertIn(f'P(B) = {e["K"]} / {e["N"]} = {p4(e["p"])}', card)
        self.assertIn(f'Unidad de conteo: «sucursal» ({len(e["y"])} unidades)', card)
        self.assertIn('Semilla: 2024', card)
        self.assertIn('<option value="si" selected>si</option>', card)
        self.assertIn('<option value="sucursal" selected>sucursal</option>', card)
        self.assertNotIn('Todavía falta definir', card)
        for url, ident in ((EMPIRICA, 'secEmpirica'), (POISSON, 'secPoisson')):
            sec = self._sec(url, ident)
            self.assertNotIn(AVISO, sec, url)
            self.assertIn(CALCULAR_BOTON, sec, url)
        # sent naming a submenu page, the definition is still the main page's
        r = self._definir(unidad='nivel', pagina='empirica')
        self.assertRedirects(r, PRINCIPAL, fetch_redirect_response=False)
        self.assertEqual(self._estado()['unidad'], 'nivel')
        html = self._definir(fetch=True)
        self.assertEqual(html.count('id="cardDefinicion"'), 1)
        self.assertNotIn('<html', html)
        for ident in ('secEmpirica', 'secBinomial', 'secPoisson'):
            self.assertNotIn(f'id="{ident}"', html)

    def test_definiciones_invalidas_no_cambian_lo_guardado(self):
        self._armar_tabla()
        self._evento3()
        self._definir()
        antes3, antes5 = self._estado3(), self._estado()
        casos = ((dict(b=('fraude', '')), 'Elegí la columna y el valor del evento B.'),
                 (dict(b=('fraude', 'quizas')), '«quizas» no es un valor de «fraude».'),
                 (dict(unidad=''), 'Elegí la columna de la unidad de conteo.'),
                 (dict(unidad='fraude'), 'Elegí para la unidad de conteo una columna distinta de la del evento B.'),
                 (dict(unidad='monto'), '«monto» no sirve como unidad de conteo: elegí una columna categórica cuyas '
                                        'categorías agrupen varias filas.'),
                 (dict(semilla='-3'), 'La semilla debe ser un número entero mayor o igual a 0.'),
                 (dict(semilla='abc'), 'La semilla debe ser un número entero mayor o igual a 0.'))
        for cambios, mensaje in casos:
            html = self._definir(fetch=True, **cambios)
            self.assertIn(mensaje, self._seccion(html, 'cardDefinicion'), mensaje)
            self.assertEqual(self._estado3(), antes3, mensaje)
            self.assertEqual(self._estado(), antes5, mensaje)
        r = self._definir(b=('fraude', 'quizas'), pagina='poisson')
        self.assertRedirects(r, PRINCIPAL, fetch_redirect_response=False)
        self.assertIn('«quizas» no es un valor de «fraude».', self._html(PRINCIPAL))

    def test_secciones_avisan_mientras_falta_la_definicion(self):
        self._armar_tabla()
        secciones = ((EMPIRICA, 'secEmpirica'), (EMPIRICA, 'secEsperanza'), (MODELOS, 'secBinomial'),
                     (MODELOS, 'secHipergeometrica'), (MODELOS, 'secPoblacionPequena'), (POISSON, 'secPoisson'),
                     (POISSON, 'secAproximacion'), (POISSON, 'secSimulacion'))
        for paso in ('nada', 'solo_b'):
            if paso == 'solo_b':
                self._evento3()
                card = self._seccion(self._html(PRINCIPAL), 'cardDefinicion')
                self.assertIn('B: «fraude» es «si»', card)
                self.assertIn('<option value="si" selected>si</option>', card)
                self.assertIn('Todavía falta definir la unidad de conteo.', card)
            for url, ident in secciones:
                html = self._html(url)
                self.assertNotIn('id="cardDefinicion"', html, (paso, url))
                sec = self._seccion(html, ident)
                self.assertIn(AVISO_LINK, sec, (paso, ident))
                self.assertNotIn(CALCULAR_BOTON, sec, (paso, ident))
        html = self._fetch(pagina='poisson', accion='poisson')
        sec = self._seccion(html, 'secPoisson')
        self.assertIn(f'<p class="small text-danger mb-2">{AVISO}</p>', sec)
        self.assertIsNone(self._estado())
        r = self._post(pagina='poisson', accion='poisson')
        self.assertRedirects(r, POISSON, fetch_redirect_response=False)
        self.assertEqual([str(m) for m in get_messages(r.wsgi_request)], [AVISO])
        self._definir()
        self.assertIn(CALCULAR_BOTON, self._sec(POISSON, 'secPoisson'))

    def test_sesiones_sin_las_claves_nuevas_funcionan(self):
        self._armar_tabla()
        sesion = self.client.session
        sesion['probabilidad_modulo3'] = {'ventas.csv': {'evento': {'b_columna': 'fraude', 'b_valor': 'si'}}}
        sesion['modelos_modulo5'] = {'ventas.csv': {}}
        sesion.save()
        for url in (PRINCIPAL, EMPIRICA, MODELOS, POISSON, INFORME):
            self.assertEqual(self.client.get(url).status_code, 200, url)
        self.assertIn('name="semilla" value="12345"', self._seccion(self._html(), 'cardDefinicion'))
        sesion = self.client.session
        sesion['modelos_modulo5'] = {'ventas.csv': {'unidad': 'sucursal'}}
        sesion.save()
        self._post(pagina='poisson', accion='simulacion', opcion='10')
        self.assertEqual(self._estado()['pedidos'], [{'accion': 'simulacion', 'opcion': '10', 'grafico': False}])
        self.assertIn('Semilla: 12345', self._sec(POISSON, 'secSimulacion'))


class Modulo5CompartidoTests(Modulo5Base):
    """B and the seed live in the state of 3. Conteo y Probabilidad: one event and one seed for modules 3 to 5;
    A is never touched."""

    def setUp(self):
        super().setUp()
        self._armar_tabla()

    def test_b_y_semilla_definidos_en_modulo5_aparecen_en_modulos_3_y_4(self):
        self._evento3()
        self._definir(b=('nivel', 'alto'), semilla='2024')
        self.assertEqual(self._estado3()['evento'],
                         {'b_columna': 'nivel', 'b_valor': 'alto', 'a_columna': 'tipo', 'a_valor': 'A'})
        html3 = self._html('/modulo-3/')
        self.assertIn('B: «nivel» es «alto»', self._seccion(html3, 'cardEventos'))
        self.assertIn('A: «tipo» es «A»', self._seccion(html3, 'cardEventos'))
        self.assertIn('name="semilla" value="2024"', self._seccion(html3, 'cardSemilla'))
        self.assertIn('B: «nivel» es «alto»', self._seccion(self._html('/modulo-4/'), 'cardDefinicion'))

    def test_b_y_semilla_cambiados_en_modulos_3_y_4_cambian_en_modulo5(self):
        self._definir()
        self._evento3(b=('tipo', 'B'), a=('fraude', 'no'))
        self._semilla3('7')
        card = self._seccion(self._html(PRINCIPAL), 'cardDefinicion')
        self.assertIn('B: «tipo» es «B»', card)
        self.assertIn('name="semilla" value="7"', card)
        self.assertEqual(self._estado()['unidad'], 'sucursal')
        self.client.post('/modulo-4/calcular/', {'pagina': 'principal', 'accion': 'definir', 'b_columna': 'nivel',
                                                 'b_valor': 'bajo', 'particion': 'tipo', 'orden': ''})
        self.assertIn('B: «nivel» es «bajo»', self._seccion(self._html(PRINCIPAL), 'cardDefinicion'))
        self._post(pagina='empirica', accion='empirica')
        e = self._esperado(b=('nivel', 'bajo'))
        sec = self._sec(EMPIRICA, 'secEmpirica')
        pmf = e['y'].value_counts(normalize=True).sort_index()
        for v in pmf.index:
            self.assertIn(f'<td>{v}</td>', sec)

    def test_b_igual_a_la_columna_de_unidad_pide_definir_de_nuevo(self):
        self._definir()
        self._evento3(b=('sucursal', 'S1'))
        card = self._seccion(self._html(PRINCIPAL), 'cardDefinicion')
        self.assertIn('Todavía falta definir la unidad de conteo.', card)
        self.assertIn(AVISO_LINK, self._sec(EMPIRICA, 'secEmpirica'))


class Modulo5CalculosTests(Modulo5Base):

    def setUp(self):
        super().setUp()
        self._armar_tabla()
        self._definir()

    def test_variable_empirica_funcion_de_probabilidad_y_distribucion(self):
        self._post(pagina='empirica', accion='empirica')
        e = self._esperado()
        y = e['y']
        pmf = y.value_counts(normalize=True).sort_index()
        cnt = y.value_counts().sort_index()
        cdf = pmf.cumsum()
        self.assertTrue((pmf >= 0).all())
        self.assertTrue(math.isclose(pmf.sum(), 1))
        sec = self._sec(EMPIRICA, 'secEmpirica')
        self.assertIn('Y = casos con B por «sucursal»', sec)
        self.assertIn(f'B: «fraude» es «si» · unidad de conteo: «sucursal» · {len(y)} unidades con {e["N"]} filas · '
                      'filas sin dato en «sucursal»: 0 (excluidas)', sec)
        self.assertEqual(re.findall(r'<th[^>]*>([^<]*)</th>', sec)[:4],
                         ['y', 'Unidades', 'p(y) = P(Y = y)', 'F(y) = P(Y ≤ y)'])
        for v in pmf.index:
            self.assertIn(fila(v, int(cnt[v]), p4(pmf[v]), p4(cdf[v])), sec)
        self.assertIn('p(y) ≥ 0 para cada y → se verifica', sec)
        self.assertIn(f'Σ p(y) = {p4(pmf.sum())} → se verifica', sec)
        self.assertIn(f'P(Y = 0) = {p4(pmf.get(0, 0.0))}', sec)
        self.assertIn(f'P(Y ≤ 1) = F(1) = {p4(pmf[pmf.index <= 1].sum())}', sec)
        self.assertIn(f'P(Y ≥ 1) = 1 − P(Y = 0) = {p4(pmf[pmf.index >= 1].sum())}', sec)
        self.assertIn(f'P(Y > 1) = 1 − F(1) = {p4(pmf[pmf.index > 1].sum())}', sec)

    def test_filas_sin_dato_en_la_unidad_se_excluyen(self):
        self._definir(unidad='tipo')
        self._post(pagina='empirica', accion='empirica')
        e = self._esperado('tipo')
        self.assertIn(f'{len(e["y"])} unidades con {e["N"] - 1} filas · filas sin dato en «tipo»: 1 (excluidas)',
                      self._sec(EMPIRICA, 'secEmpirica'))

    def test_esperanza_y_varianza_iguales_a_media_y_varianza_de_los_datos(self):
        self._post(pagina='empirica', accion='esperanza')
        y = self._esperado()['y']
        pmf = y.value_counts(normalize=True).sort_index()
        valores = pmf.index.to_numpy()
        esperanza = float((valores * pmf).sum())
        e2 = float((valores ** 2 * pmf).sum())
        var = e2 - esperanza ** 2
        self.assertTrue(math.isclose(esperanza, y.mean()))
        self.assertTrue(math.isclose(var, y.var(ddof=0), abs_tol=1e-12))
        sec = self._sec(EMPIRICA, 'secEsperanza')
        for v in pmf.index:
            self.assertIn(fila(v, p4(pmf[v]), p4(v * pmf[v]), p4(v ** 2 * pmf[v])), sec)
        self.assertIn(fila('Total', p4(pmf.sum()), p4(esperanza), p4(e2)), sec)
        self.assertIn(f'E(Y) = Σ y · p(y) = {p4(esperanza)}', sec)
        self.assertIn(f'E(Y²) = Σ y² · p(y) = {p4(e2)}', sec)
        self.assertIn(f'Var(Y) = E(Y²) − [E(Y)]² = {p4(e2)} − {p4(esperanza)}² = {p4(var)}', sec)
        self.assertIn(f'Desvío estándar σ(Y) = √Var(Y) = {p4(math.sqrt(var))}', sec)
        self.assertIn(f'Media de Y en las {len(y)} unidades: {p4(y.mean())} → coincide con E(Y)', sec)
        self.assertIn(f'Varianza de Y en las unidades (ddof=0): {p4(y.var(ddof=0))} → coincide con Var(Y)', sec)

    def test_binomial_propia_contra_scipy_y_probabilidades(self):
        e = self._esperado()
        n, p = 10, e['p']
        self._post(pagina='modelos', accion='binomial', opcion='10')
        sec = self._sec(MODELOS, 'secBinomial')
        self.assertIn(f'Binomial(n = 10, p = {p4(p)})', sec)
        self.assertIn('Ensayos de Bernoulli: cada extracción da B (éxito) o no B (fracaso).', sec)
        self.assertIn('Independencia: las extracciones son con reposición, el resultado de una no cambia las demás.',
                      sec)
        self.assertIn(f'p constante: en cada extracción P(B) = K / N = {e["K"]} / {e["N"]} = {p4(p)}.', sec)
        for k in range(n + 1):
            propia, scipy_ = pmf_comb(k, n, p), stats.binom.pmf(k, n, p)
            self.assertTrue(math.isclose(propia, scipy_, rel_tol=1e-9, abs_tol=1e-15))
            self.assertIn(fila(k, p4(propia), p4(scipy_), 'sí'), sec)
        self.assertIn('pmf_binomial y scipy.stats.binom.pmf coinciden para k = 0 … 10 → se verifica', sec)
        self.assertIn(f'P(Z = 0) = {p4(stats.binom.pmf(0, n, p))}', sec)
        self.assertIn(f'P(Z = 1) = {p4(stats.binom.pmf(1, n, p))}', sec)
        self.assertIn(f'P(Z ≤ 2) = binom.cdf(2, n, p) = {p4(stats.binom.cdf(2, n, p))}', sec)
        self.assertIn(f'P(Z ≥ 1) = binom.sf(0, n, p) = {p4(stats.binom.sf(0, n, p))}', sec)
        self.assertIn(f'E(Z) = n · p = 10 · {p4(p)} = {p4(n * p)}', sec)
        self.assertIn(f'Var(Z) = n · p · (1 − p) = {p4(n * p * (1 - p))}', sec)
        self.assertIn(f'p = {p4(p)} < 0.5: asimetría positiva, la probabilidad se concentra en valores bajos de k y '
                      'la cola se extiende hacia la derecha.', sec)

    def test_binomial_acumula_tarjetas_por_n_y_rechaza_n_invalido(self):
        self._post(pagina='modelos', accion='binomial', opcion='10')
        self._post(pagina='modelos', accion='binomial', opcion='5')
        self._post(pagina='modelos', accion='binomial', opcion='5')
        self.assertEqual(self._estado()['pedidos'], [{'accion': 'binomial', 'opcion': '10', 'grafico': False},
                                                     {'accion': 'binomial', 'opcion': '5', 'grafico': False}])
        sec = self._sec(MODELOS, 'secBinomial')
        self.assertEqual(sec.count(LIMPIAR), 2)
        self.assertIn('pmf_binomial y scipy.stats.binom.pmf coinciden para k = 0 … 5 → se verifica', sec)
        self.assertIn(CALCULAR_BOTON, sec)  # the form stays to add another n
        antes = self._estado()
        for malo in ('0', 'abc', '', '1001', '2.5'):
            html = self._fetch(pagina='modelos', accion='binomial', opcion=malo)
            self.assertIn('n debe ser un número entero entre 1 y 1000.', self._seccion(html, 'secBinomial'), malo)
            self.assertEqual(self._estado(), antes, malo)
        html = self._fetch(pagina='modelos', accion='hipergeometrica', opcion='32')
        self.assertIn('n debe ser un número entero entre 1 y 31.', self._seccion(html, 'secHipergeometrica'))
        self.assertEqual(self._estado(), antes)
        self._post(pagina='modelos', accion='quitar', objetivo='binomial', opcion='10')
        self.assertEqual(self._estado()['pedidos'], [{'accion': 'binomial', 'opcion': '5', 'grafico': False}])

    def test_hipergeometrica_con_el_orden_de_scipy_y_regla_del_5(self):
        e = self._esperado()
        N, K, n, p = e['N'], e['K'], 10, e['p']
        self._post(pagina='modelos', accion='hipergeometrica', opcion='10')
        sec = self._sec(MODELOS, 'secHipergeometrica')
        self.assertIn(f'Hipergeométrica(N = {N}, K = {K}, n = 10)', sec)
        self.assertIn(f'scipy.stats.hypergeom(M, n, N) usa el orden población, éxitos, extracciones: M = N = {N} '
                      f'filas, n = K = {K} casos con B, N = n = 10 extracciones.', sec)
        hiper = stats.hypergeom(N, K, n)
        diferencias = []
        for k in range(n + 1):
            b, h = stats.binom.pmf(k, n, p), hiper.pmf(k)
            diferencias.append(abs(b - h))
            self.assertIn(fila(k, p4(b), p4(h), p4(abs(b - h))), sec)
        self.assertIn(f'Diferencia máxima: {p4(max(diferencias))}', sec)
        fpc = (N - n) / (N - 1)
        self.assertTrue(math.isclose(hiper.var(), n * p * (1 - p) * fpc))
        self.assertIn(f'E(Z) = n · K / N = {p4(n * K / N)} en los dos modelos', sec)
        self.assertIn(f'Var binomial = n · p · (1 − p) = {p4(n * p * (1 - p))}', sec)
        self.assertIn(f'Var hipergeométrica = n · p · (1 − p) · (N − n) / (N − 1) = {p4(hiper.var())}', sec)
        self.assertIn(f'Corrección por población finita (N − n) / (N − 1) = ({N} − 10) / ({N} − 1) = {p4(fpc)}', sec)
        self.assertIn(f'n / N = 10 / {N} = {pct(n / N)}', sec)
        self.assertIn('n / N > 5 %: la binomial no es una buena aproximación; conviene usar la hipergeométrica, que '
                      'tiene menor varianza.', sec)

    def test_poisson_observado_contra_esperado_con_fila_de_cola(self):
        self._post(pagina='poisson', accion='poisson')
        y = self._esperado()['y']
        lam, u = float(y.mean()), len(y)
        sec = self._sec(POISSON, 'secPoisson')
        self.assertIn(f'Poisson(λ = {p4(lam)}) para Y por «sucursal»', sec)
        self.assertIn(f'λ = media de Y en las {u} unidades = {p4(lam)}', sec)
        for v in (0, 1, 2):
            pr = stats.poisson.pmf(v, lam)
            self.assertIn(fila(v, int((y == v).sum()), p4(pr), p4(u * pr)), sec)
        cola = stats.poisson.sf(2, lam)
        self.assertIn(fila('3 o más', int((y >= 3).sum()), p4(cola), p4(u * cola)), sec)
        self.assertIn(fila('Total', u, '1.0000', p4(u)), sec)
        d = y.var(ddof=0) / lam
        self.assertIn(f'Media de Y = {p4(lam)} · Varianza de Y (ddof=0) = {p4(y.var(ddof=0))} · '
                      f'Varianza / media = {p4(d)}', sec)
        self.assertLess(d, 0.8)
        self.assertIn('Subdispersión: la varianza es menor que la media.', sec)
        self.assertIn('El modelo de Poisson no es razonable para Y. Falla el supuesto de conteo sin tope', sec)

    def test_poisson_con_sobredispersion(self):
        self._definir(unidad='tipo')
        self._post(pagina='poisson', accion='poisson')
        y = self._esperado('tipo')['y']
        self.assertGreater(y.var(ddof=0) / y.mean(), 1.2)
        sec = self._sec(POISSON, 'secPoisson')
        self.assertIn('Sobredispersión: la varianza es mayor que la media.', sec)
        self.assertIn('El modelo de Poisson no es razonable para Y. Falla el supuesto de tasa constante', sec)

    def test_aproximacion_binomial_100_por_poisson(self):
        self._post(pagina='poisson', accion='aproximacion')
        p = self._esperado()['p']
        lam = 100 * p
        sec = self._sec(POISSON, 'secAproximacion')
        self.assertIn(f'n = 100 · p = {p4(p)} · λ = n · p = {p4(lam)}', sec)
        diferencias = []
        for k in tres_k(lam):
            b, q = stats.binom.cdf(k, 100, p), stats.poisson.cdf(k, lam)
            diferencias.append(abs(b - q))
            self.assertIn(fila(k, p4(b), p4(q), p4(abs(b - q))), sec)
        self.assertIn('n = 100 ≥ 100 → se cumple', sec)
        self.assertIn(f'p = {p4(p)} > 0.05 → no se cumple', sec)
        self.assertIn(f'No se cumplen las dos condiciones: con p > 0.05 la varianza binomial n · p · (1 − p) = '
                      f'{p4(lam * (1 - p))} queda por debajo de la de Poisson (λ = {p4(lam)}) y la aproximación '
                      f'pierde precisión (diferencia máxima {p4(max(diferencias))}). Conviene usar la binomial exacta.',
                      sec)

    def _simular(self, semilla, n=10):
        e = self._esperado()
        arr = e['es_b'].to_numpy()
        rng = np.random.default_rng(semilla)
        con = arr[rng.integers(0, e['N'], size=(SIMULACIONES, n))].sum(axis=1)
        sin = np.array([arr[rng.choice(e['N'], size=n, replace=False)].sum() for _ in range(SIMULACIONES)])
        return e, con, sin

    def test_simulacion_con_la_semilla_contra_los_modelos(self):
        self._post(pagina='poisson', accion='simulacion', opcion='10')
        e, con, sin = self._simular(12345)
        N, K, p, n = e['N'], e['K'], e['p'], 10
        sec = self._sec(POISSON, 'secSimulacion')
        self.assertIn('Semilla: 12345 · rng = np.random.default_rng(12345)', sec)
        for k in range(n + 1):
            self.assertIn(fila(k, p4((con == k).mean()), p4(stats.binom.pmf(k, n, p)), p4((sin == k).mean()),
                               p4(stats.hypergeom.pmf(k, N, K, n))), sec)
        self.assertIn(fila('Con reposición', p4(con.mean()), p4(n * p), p4(con.var()), p4(n * p * (1 - p))), sec)
        self.assertIn(fila('Sin reposición', p4(sin.mean()), p4(n * K / N), p4(sin.var()),
                           p4(stats.hypergeom(N, K, n).var())), sec)
        self.assertIn('Qué modelo corresponde a cada conteo', sec)
        self.assertIn(fila('Z con reposición, n = 10', f'Binomial(n = 10, p = {p4(p)})',
                           'Extracciones independientes con la misma p = P(B) en cada una.'), sec)
        self.assertIn(fila('Z sin reposición, n = 10', f'Hipergeométrica(N = {N}, K = {K}, n = 10)',
                           f'Es el modelo exacto; n / N = {pct(n / N)} > 5 %: la binomial no es una buena '
                           'aproximación.'), sec)
        for inicio in ('<tr><td>Y: casos con B por unidad</td>', '<tr><td>Población pequeña, n = 20 % de N</td>',
                       '<tr><td>Z con n = 100</td>'):
            self.assertIn(inicio, sec)

    def _sec_sin_token(self, url, ident):
        return re.sub(r'name="csrfmiddlewaretoken" value="[^"]*"', '', self._sec(url, ident))

    def test_misma_semilla_mismos_resultados_y_otra_semilla_cambia(self):
        self._post(pagina='poisson', accion='simulacion', opcion='10')
        primera = self._sec_sin_token(POISSON, 'secSimulacion')
        self._semilla3('7')
        otra = self._sec_sin_token(POISSON, 'secSimulacion')
        self.assertNotEqual(otra, primera)
        _e, con, _sin = self._simular(7)
        self.assertIn(f'<td class="text-end">{p4(con.mean())}</td>', otra)
        self._definir(semilla='12345')
        self.assertEqual(self._sec_sin_token(POISSON, 'secSimulacion'), primera)

    def test_cada_grafico_aparece_solo_al_pedirlo_y_limpiar_lo_quita(self):
        for pagina, url, accion, ident, boton, opcion in CON_GRAFICO:
            html = self._fetch(pagina=pagina, accion=accion, opcion=opcion)
            sec = self._seccion(html, ident)
            self.assertNotIn('<img', sec, accion)
            self.assertIn(f'<button class="btn btn-primary px-4" type="submit">{boton}</button>', sec, accion)
            self.assertIn(LIMPIAR, sec, accion)
            self.assertNotIn('<html', html)
            self.assertNotIn('id="cardDefinicion"', html)
            html = self._fetch(pagina=pagina, accion='grafico', objetivo=accion, opcion=opcion)
            sec = self._seccion(html, ident)
            self.assertIn(IMAGEN, sec, accion)
            self.assertNotIn(f'>{boton}</button>', sec, accion)
            self.assertTrue(next(p for p in self._estado()['pedidos'] if p['accion'] == accion)['grafico'])
            self._post(pagina=pagina, accion='quitar', objetivo=accion, opcion=opcion)
            sec = self._sec(url, ident)
            self.assertNotIn('<img', sec, accion)
            self.assertNotIn('Limpiar', sec, accion)
        self.assertEqual(self._estado()['pedidos'], [])

    def test_secciones_sin_grafico_y_errores_no_cambian_el_estado(self):
        html = self._fetch(pagina='poisson', accion='grafico', objetivo='poisson', opcion='')
        self.assertIn('Primero calculá el resultado.', self._seccion(html, 'secPoisson'))
        html = self._fetch(pagina='empirica', accion='quitar', objetivo='esperanza', opcion='')
        self.assertIn('No hay un resultado para limpiar.', self._seccion(html, 'secEsperanza'))
        self.assertEqual(self._estado()['pedidos'], [])
        for pagina, url, accion, ident, opcion in SIN_GRAFICO:
            self._post(pagina=pagina, accion=accion)
            antes = self._estado()
            sec = self._sec(url, ident)
            self.assertIn(LIMPIAR, sec)
            self.assertNotIn(CALCULAR_BOTON, sec)  # no fields: one card, the button goes away
            self.assertNotIn('Gráfico', sec)
            html = self._fetch(pagina=pagina, accion='grafico', objetivo=accion, opcion=opcion)
            self.assertIn('Este resultado no tiene gráfico.', self._seccion(html, ident))
            self.assertEqual(self._estado(), antes)
            self._post(pagina=pagina, accion=accion)
            self.assertEqual(self._estado(), antes)

    def test_poblacion_pequena_valida_la_columna(self):
        html = self._fetch(pagina='modelos', accion='poblacion', opcion='fraude')
        self.assertIn('Elegí para la población pequeña una columna distinta de la del evento B.',
                      self._seccion(html, 'secPoblacionPequena'))
        html = self._fetch(pagina='modelos', accion='poblacion', opcion='monto')
        self.assertIn('«monto» no es una columna categórica para agrupar.', self._seccion(html, 'secPoblacionPequena'))
        self.assertEqual(self._estado()['pedidos'], [])
        sec = self._sec(MODELOS, 'secPoblacionPequena')
        select = sec[sec.index('name="opcion"'):]
        self.assertEqual(re.findall(r'<option value="([^"]*)"', select[:select.index('</select>')]),
                         ['tipo', 'nivel', 'sucursal'])

    def test_pagina_usa_fetch_en_el_lugar(self):
        html = self._html(POISSON)
        self.assertIn("headers: {'X-Requested-With': 'fetch'}", html)
        self.assertIn('window.scrollTo(0, y)', html)
        self.assertIn('id="zonaModulo5"', html)
        r = self._post(pagina='poisson', accion='poisson')
        self.assertRedirects(r, POISSON, fetch_redirect_response=False)
        html = self._fetch(pagina='empirica', accion='empirica')
        self.assertNotIn('id="secPoisson"', html)  # only this page's sections


class Modulo5PoblacionPequenaTests(Modulo5Base):
    archivo = 'grande.csv'

    def _datos_iniciales(self):
        return df_grande()

    def setUp(self):
        super().setUp()
        self.client.post('/seleccionar-dataset/', {'dataset_nombre': 'grande.csv'})
        self._armar_tabla(('monto', 'zona', 'canal', 'compra'))
        self._definir(b=('compra', 'si'), unidad='zona')

    def _comprobar(self, sec, N, K, n):
        p = K / N
        hiper = stats.hypergeom(N, K, n)
        for k in range(n + 1):
            b, h = stats.binom.pmf(k, n, p), hiper.pmf(k)
            self.assertIn(fila(k, p4(b), p4(h), p4(abs(b - h))), sec)
        fpc = (N - n) / (N - 1)
        self.assertIn(f'Corrección por población finita (N − n) / (N − 1) = ({N} − {n}) / ({N} − 1) = {p4(fpc)}', sec)
        self.assertIn(f'Var binomial = n · p · (1 − p) = {p4(n * p * (1 - p))}', sec)
        self.assertIn(f'Var hipergeométrica = n · p · (1 − p) · (N − n) / (N − 1) = {p4(hiper.var())}', sec)
        self.assertIn(f'n / N = {n} / {N} = {pct(n / N)}', sec)
        self.assertIn(f'En esta población n / N = {pct(n / N)}: la varianza real es la binomial multiplicada por '
                      f'{p4(fpc)}.', sec)
        self.assertIn('La binomial supone p constante en cada extracción.', sec)

    def test_categoria_con_entre_50_y_300_casos(self):
        self._post(pagina='modelos', accion='poblacion', opcion='zona')
        e = self._esperado('zona', ('compra', 'si'))
        df = e['df']
        este = df['zona'].eq('este')
        N, K = int(este.sum()), int(e['es_b'][este].sum())
        n = round(0.2 * N)
        self.assertEqual((N, n), (220, 44))
        sec = self._sec(MODELOS, 'secPoblacionPequena')
        self.assertIn('Población pequeña: «zona» = «este»', sec)
        self.assertIn(f'Categoría «este» de «zona»: {N} casos (entre 50 y 300).', sec)
        self.assertIn(f'N = {N} filas · K = {K} casos con B · p = K / N = {p4(K / N)} · n = round(20 % de N) = {n} '
                      'extracciones sin reposición', sec)
        self._comprobar(sec, N, K, n)

    def test_sin_categoria_en_el_rango_usa_una_muestra_con_la_semilla(self):
        self._semilla3('2024')
        self._post(pagina='modelos', accion='poblacion', opcion='canal')
        e = self._esperado('zona', ('compra', 'si'))
        rng = np.random.default_rng(2024)
        filas = rng.choice(e['df'].index.to_numpy(), size=100, replace=False)
        N, K, n = 100, int(e['es_b'][filas].sum()), 20
        sec = self._sec(MODELOS, 'secPoblacionPequena')
        self.assertIn('Población pequeña: muestra aleatoria de 100 filas', sec)
        self.assertIn('Ninguna categoría de «canal» tiene entre 50 y 300 casos: se usa una muestra aleatoria de 100 '
                      'filas de la tabla de trabajo con rng = np.random.default_rng(2024).', sec)
        self.assertIn(f'N = 100 filas · K = {K} casos con B · p = K / N = {p4(K / N)} · n = round(20 % de N) = 20 '
                      'extracciones sin reposición', sec)
        self._comprobar(sec, N, K, n)

    def test_hipergeometrica_con_poblacion_grande_cumple_la_regla_del_5(self):
        self._post(pagina='modelos', accion='hipergeometrica', opcion='10')
        sec = self._sec(MODELOS, 'secHipergeometrica')
        self.assertIn(f'n / N = 10 / 800 = {pct(10 / 800)}', sec)
        self.assertIn('n / N ≤ 5 %: la binomial es una buena aproximación de la hipergeométrica (extraer sin '
                      'reposición casi no cambia la proporción de B).', sec)


class Modulo5InformeTests(Modulo5Base):

    def test_informe_sin_resultados_lo_avisa(self):
        self._armar_tabla()
        html = self._html(INFORME)
        self.assertIn('Informe de Variables Aleatorias Discretas y Modelos de Probabilidad', html)
        self.assertIn(f'Todavía no hay resultados trabajados en {TITULO}', html)
        self.assertIn('onclick="window.print()">Descargar PDF</button>', html)
        self.assertIn('@media print', html)
        self.assertIn('Sin evento B ni unidad de conteo definidos.', html)
        self.assertNotIn('<img', html)

    def test_informe_recoge_definicion_resultados_y_graficos(self):
        self._armar_tabla()
        self._definir(semilla='2024')
        for pagina, accion, opcion in TODOS:
            self._post(pagina=pagina, accion=accion, opcion=opcion)
        html = self._html(INFORME)
        self.assertNotIn('<img', html)
        for ident in ('infDefinicion', 'infEmpirica', 'infEsperanza', 'infBinomial', 'infHipergeometrica',
                      'infPoblacionPequena', 'infPoisson', 'infAproximacion', 'infSimulacion'):
            self.assertIn(f'id="{ident}"', html)
        self.assertIn('B: «fraude» es «si»', html)
        self.assertIn('Unidad de conteo: «sucursal»', html)
        self.assertIn('Semilla: 2024', html)
        self.assertNotIn('Todavía no hay resultados', html)
        self.assertNotIn('Limpiar', html)
        self.assertNotIn('<form', html)
        self.assertEqual(re.findall(r'<span class="numero">([^<]*)</span>', html),
                         ['Ω', '1', '2', '3', '4', '5', '6', '7', '8'])
        e = self._esperado()
        self.assertIn(f'P(Z ≤ 2) = binom.cdf(2, n, p) = {p4(stats.binom.cdf(2, 10, e["p"]))}', html)
        self.assertIn(f'λ = media de Y en las {len(e["y"])} unidades = {p4(e["y"].mean())}', html)
        for pagina, _url, accion, _ident, _boton, opcion in CON_GRAFICO:
            self._post(pagina=pagina, accion='grafico', objetivo=accion, opcion=opcion)
        self.assertEqual(self._html(INFORME).count(IMAGEN), len(CON_GRAFICO))

    def test_textos_profesionales_sin_numeracion_ni_referencias_academicas(self):
        self._armar_tabla()
        self._definir()
        for pagina, accion, opcion in TODOS:
            self._post(pagina=pagina, accion=accion, opcion=opcion)
        for pagina, _url, accion, _ident, _boton, opcion in CON_GRAFICO:
            self._post(pagina=pagina, accion='grafico', objetivo=accion, opcion=opcion)
        for url in (PRINCIPAL, EMPIRICA, MODELOS, POISSON, INFORME):
            html = self._html(url)
            self.assertEqual(textos_no_profesionales(html), [], url)
            for palabra in ('roles', ' rol ', 'rol:', 'página principal', 'de arriba'):
                self.assertNotIn(palabra, html.lower(), url)
        descripciones = {
            EMPIRICA: 'Y = cantidad de casos con B en una unidad elegida al azar: función de probabilidad p(y), '
                      'función de distribución F(y), esperanza y varianza.',
            MODELOS: 'Cantidad de casos con B en n extracciones: binomial con reposición, hipergeométrica sin '
                     'reposición, regla del 5 % y población pequeña con la corrección por población finita.',
            POISSON: 'Ajuste de Poisson a Y, aproximación de la binomial por Poisson y simulación con la semilla '
                     'compartida con 3. Conteo y Probabilidad.'}
        for url, texto in descripciones.items():
            self.assertIn(f'<p class="small text-muted mb-3">{texto}</p>', self._html(url), url)
        titulos = {PRINCIPAL: ('Definición', 'Tabla de trabajo'),
                   EMPIRICA: ('Función de probabilidad y de distribución de Y', 'Esperanza y varianza de Y'),
                   MODELOS: ('Modelo binomial (con reposición)', 'Modelo hipergeométrico (sin reposición)',
                             'Población pequeña'),
                   POISSON: ('Ajuste de Poisson a Y', 'Aproximación de la binomial por Poisson',
                             'Simulación con la semilla')}
        for url, esperados in titulos.items():
            self.assertEqual(re.findall(r'<h3 class="h5 mb-0 fw-normal">([^<]*)</h3>', self._html(url)),
                             list(esperados), url)
        self.assertIn('<p class="etiqueta fw-semibold mb-2">Estadística · Análisis de datos</p>', self._html(INFORME))
