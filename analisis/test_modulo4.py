"""4. Probabilidad y Teorema de Bayes over the work table of 1. Preparación (the same one modules 2 and 3 use).

Main page: the shared definition (event B, shared with 3. Conteo y Probabilidad, and the partition), the work
table and Exportar Informe. Submenu pages: Partición y árbol, Probabilidad total y Bayes; they show no definition
card, only a notice with a link to the main page while it is missing. Every expected value is computed here with pandas on the same data read back from the file.
"""
import html as html_lib
import math
import os
import re
import shutil
import tempfile
from unittest import mock

import pandas as pd
from django.contrib.messages import get_messages
from django.test import TestCase
from django.urls import resolve, reverse

from analisis import views, views_modulo4
from analisis.services import data_loader
from analisis.services.unidad4_probabilidad import bayes
from analisis.tests import df_ejemplo, ORDEN_O, textos_no_profesionales

PRINCIPAL, PARTICION, BAYES = '/modulo-4/', '/modulo-4/particion/', '/modulo-4/bayes/'
INFORME, CALCULAR = '/modulo-4/informe/', '/modulo-4/calcular/'
IMAGEN = '<img class="img-fluid" src="data:image/png;base64,'
AVISO = 'Definí el evento B y la partición en «4. Probabilidad y Teorema de Bayes» para calcular.'
AVISO_LINK = f'{AVISO} <a href="/modulo-4/">Ir a la definición</a>'
SUB = '₀₁₂₃₄₅₆₇₈₉'


def fila(*celdas):
    """A result-table row as the module renders it: first cell plain, the rest right-aligned."""
    return '<tr><td>{}</td>{}</tr>'.format(celdas[0], ''.join(f'<td class="text-end">{c}</td>' for c in celdas[1:]))


def p4(x):
    return f'{x:.4f}'


def nombres(categorias):
    textos = [f'«{c}»' for c in categorias]
    return textos[0] if len(textos) == 1 else ', '.join(textos[:-1]) + ' y ' + textos[-1]


class Modulo4Base(TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.ds_dir = os.path.join(self.tmp, 'datasets')
        os.makedirs(self.ds_dir)
        df_ejemplo().to_csv(os.path.join(self.ds_dir, 'ventas.csv'), index=False)
        self.patch = mock.patch.object(data_loader, 'DATASETS_DIR', self.ds_dir)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _armar_tabla(self, columnas=('monto', 'items', 'tipo', 'nivel', 'fraude', 'sucursal')):
        self.client.post('/modulo-1/tabla/', {'columnas': list(columnas), 'top': '5'})

    def _pob(self):
        return pd.read_csv(os.path.join(self.ds_dir, 'ventas.csv'))

    def _post(self, **datos):
        return self.client.post(CALCULAR, datos)

    def _fetch(self, **datos):
        return html_lib.unescape(self.client.post(CALCULAR, datos, HTTP_X_REQUESTED_WITH='fetch').content.decode())

    def _definir(self, b=('fraude', 'si'), particion='nivel', orden=', '.join(ORDEN_O), pagina='principal',
                 fetch=False):
        datos = dict(pagina=pagina, accion='definir', b_columna=b[0], b_valor=b[1], particion=particion, orden=orden)
        return self._fetch(**datos) if fetch else self._post(**datos)

    def _evento3(self, b=('fraude', 'si'), a=('tipo', 'A')):
        return self.client.post('/modulo-3/calcular/', {'pagina': 'principal', 'accion': 'evento', 'b_columna': b[0],
                                                        'b_valor': b[1], 'a_columna': a[0], 'a_valor': a[1]})

    def _html(self, url=PRINCIPAL):
        return html_lib.unescape(self.client.get(url).content.decode())

    def _seccion(self, html, ident):
        inicio = html.index(f'id="{ident}"')
        return html[inicio:html.index(f'<!-- fin {ident} -->', inicio)]

    def _estado(self):
        return self.client.session.get('bayes_modulo4', {}).get('ventas.csv')

    def _estado3(self):
        return self.client.session.get('probabilidad_modulo3', {}).get('ventas.csv')

    def _esperado(self, particion='nivel', orden=ORDEN_O, b=('fraude', 'si')):
        """Expected values with pandas: rows with data in the partition column, B marked on them."""
        df = self._pob()
        con = df[df[particion].notna()]
        es_b = con[b[0]].astype(str).str.strip().eq(b[1])
        n = len(con)
        conteo = con[particion].astype(str).value_counts().reindex(orden)
        priori = conteo / n
        nb = es_b.groupby(con[particion].astype(str)).sum().reindex(orden)
        veros = nb / conteo
        marca = es_b.map({True: 'B', False: 'Bᶜ'})
        post = pd.crosstab(con[particion].astype(str), marca, normalize='columns')['B'].reindex(orden)
        return {'df': df, 'excluidas': len(df) - n, 'es_b': es_b, 'n': n, 'conteo': conteo, 'priori': priori,
                'nb': nb, 'veros': veros, 'post': post, 'orden': list(orden)}


class Modulo4MenuYPrincipalTests(Modulo4Base):

    def _links_menu(self, html):
        menu = html[html.index('<ul class="nav flex-column">'):]
        menu = menu[:menu.index('</ul>')]
        return re.findall(r'<a class="([^"]*)" href="([^"]*)">([^<]*)</a>', menu)

    def test_menu_lateral_con_submenu(self):
        self._armar_tabla()
        esperado = [(PRINCIPAL, '4. Probabilidad y Teorema de Bayes'), (PARTICION, 'Partición y árbol'),
                    (BAYES, 'Probabilidad total y Bayes')]
        for url, activo in esperado:
            links = self._links_menu(self._html(url))
            textos = [t for _c, _h, t in links]
            i = textos.index('4. Probabilidad y Teorema de Bayes')
            self.assertEqual([(h, t) for _c, h, t in links[i:i + 3]], esperado, url)
            for j in (1, 2):
                self.assertIn('nav-sub', links[i + j][0].split())
            self.assertEqual([t for c, _h, t in links if 'active' in c.split()], [activo], url)
        self.assertNotIn('4. Bayes<', self._html())

    def test_clasificador_anterior_eliminado(self):
        self.assertFalse(hasattr(views, 'vista_unidad4'))
        self.assertEqual(reverse('modulo4'), PRINCIPAL)
        self.assertIs(resolve(PRINCIPAL).func, views_modulo4.vista_modulo4)
        self._armar_tabla()
        html = self._html()
        for texto in ('Naive', 'ingenuo', 'clasificador', 'Target'):
            self.assertNotIn(texto, html)

    def test_sin_tabla_de_trabajo_pide_armarla_en_preparacion(self):
        for url in (PRINCIPAL, PARTICION, BAYES):
            html = self._html(url)
            self.assertIn('Armá la tabla de trabajo en 1. Preparación', html, url)
            self.assertIn('href="/modulo-1/"', html, url)
            for ident in ('cardDefinicion', 'secParticion', 'secProbabilidadTotal', 'secBayes'):
                self.assertNotIn(f'id="{ident}"', html, url)
        r = self._post(pagina='bayes', accion='bayes')
        self.assertRedirects(r, BAYES, fetch_redirect_response=False)
        self.assertIsNone(self._estado())

    def test_principal_usa_la_tabla_de_trabajo_y_exporta(self):
        self._armar_tabla(('monto', 'tipo', 'fraude', 'sucursal'))
        html = self._html()
        self.assertIn('<h2 class="h4 fw-normal mb-1">4. Probabilidad y Teorema de Bayes</h2>', html)
        self.assertIn('n = 31 registros · 4 atributos activos', html)
        tabla = self._seccion(html, 'cardTablaModulo4')
        cabecera = tabla[:tabla.index('</thead>')]
        self.assertEqual(re.findall(r'<th>([^<]*)', cabecera), ['monto', 'tipo', 'fraude', 'sucursal'])
        self.assertIn('<a class="btn btn-primary px-4" id="btnExportarInforme" href="/modulo-4/informe/" '
                      'target="_blank" rel="noopener">Exportar Informe</a>', html)
        for palabra in ('roles', ' rol ', 'rol:'):
            self.assertNotIn(palabra, html.lower())

    def test_definicion_solo_en_la_principal_con_selectores(self):
        self._armar_tabla()
        html = self._html(PRINCIPAL)
        self.assertEqual(html.count('id="cardDefinicion"'), 1)
        self.assertLess(html.index('id="cardDefinicion"'), html.index('id="cardTablaModulo4"'))
        card = self._seccion(html, 'cardDefinicion')
        for campo in ('b_columna', 'particion'):
            select = card[card.index(f'name="{campo}"'):]
            select = select[:select.index('</select>')]
            self.assertEqual(re.findall(r'<option value="([^"]*)"', select),
                             ['items', 'tipo', 'nivel', 'fraude', 'sucursal'], campo)
        self.assertIn('name="orden"', card)
        self.assertIn('<button class="btn btn-primary px-4" type="submit">Guardar definición</button>', card)
        self.assertIn('Todavía falta definir el evento B y la partición.', card)
        # the submenu pages show no definition card, only their sections
        for url, siguiente in ((PARTICION, 'secParticion'), (BAYES, 'secProbabilidadTotal')):
            html = self._html(url)
            self.assertNotIn('id="cardDefinicion"', html, url)
            self.assertNotIn('Guardar definición', html, url)
            self.assertNotIn('name="b_columna"', html, url)
            self.assertIn(f'id="{siguiente}"', html, url)

    def test_definir_guarda_b_y_particion_y_lo_explica_en_la_principal(self):
        self._armar_tabla()
        r = self._definir()
        self.assertRedirects(r, PRINCIPAL, fetch_redirect_response=False)
        self.assertEqual(self._estado()['particion'], {'columna': 'nivel', 'orden': ORDEN_O})
        self.assertEqual(self._estado3()['evento'], {'b_columna': 'fraude', 'b_valor': 'si'})
        card = self._seccion(self._html(PRINCIPAL), 'cardDefinicion')
        self.assertIn('B: «fraude» es «si»', card)
        self.assertIn(f'Partición: «nivel» en el orden {" < ".join(ORDEN_O)} (k = 5 categorías)', card)
        self.assertIn('<option value="si" selected>si</option>', card)
        self.assertNotIn('Todavía falta definir', card)
        for url, ident in ((PARTICION, 'secParticion'), (BAYES, 'secBayes')):
            html = self._html(url)
            self.assertNotIn('id="cardDefinicion"', html, url)
            sec = self._seccion(html, ident)
            self.assertNotIn(AVISO, sec, url)
            self.assertIn('<button class="btn btn-primary px-4" type="submit">Calcular</button>', sec, url)
        # a definition sent naming a submenu page is the main page's: back to /modulo-4/
        r = self._definir(particion='sucursal', orden='', pagina='particion')
        self.assertRedirects(r, PRINCIPAL, fetch_redirect_response=False)
        self.assertEqual(self._estado()['particion']['columna'], 'sucursal')
        # fetch from the main page: the main zone with the definition card, no submenu sections
        html = self._definir(fetch=True)
        self.assertEqual(html.count('id="cardDefinicion"'), 1)
        self.assertIn('B: «fraude» es «si»', self._seccion(html, 'cardDefinicion'))
        self.assertNotIn('<html', html)
        for ident in ('secParticion', 'secProbabilidadTotal', 'secBayes'):
            self.assertNotIn(f'id="{ident}"', html)
        html = self._definir(pagina='bayes', fetch=True)
        self.assertEqual(html.count('id="cardDefinicion"'), 1)
        self.assertNotIn('id="secProbabilidadTotal"', html)
        # empty order = alphabetical or numeric order
        self._definir(particion='tipo', orden='')
        self.assertEqual(self._estado()['particion'], {'columna': 'tipo', 'orden': ['A', 'B']})

    def test_definiciones_invalidas_no_cambian_lo_guardado(self):
        self._armar_tabla()
        self._evento3()
        self._definir()
        antes3, antes4 = self._estado3(), self._estado()
        casos = ((('fraude', 'quizas'), 'nivel', '', '«quizas» no es un valor de «fraude».'),
                 (('', ''), 'nivel', '', 'Elegí la columna y el valor del evento B.'),
                 (('fraude', 'si'), '', '', 'Elegí la columna de la partición.'),
                 (('fraude', 'si'), 'fraude', '', 'Elegí para la partición una columna distinta de la del evento B.'),
                 (('fraude', 'si'), 'monto', '', '«monto» tiene demasiados valores distintos para una partición'),
                 (('fraude', 'si'), 'nivel', 'bajo, medio', 'Falta «alto» en el orden'),
                 (('fraude', 'si'), 'inexistente', '', 'La columna «inexistente» no está en la tabla de trabajo.'))
        for b, particion, orden, mensaje in casos:
            for pagina in ('principal', 'bayes'):
                html = self._definir(b=b, particion=particion, orden=orden, pagina=pagina, fetch=True)
                self.assertIn(mensaje, self._seccion(html, 'cardDefinicion'), (pagina, mensaje))
                self.assertNotIn('id="secProbabilidadTotal"', html, (pagina, mensaje))
                self.assertEqual(self._estado3(), antes3, mensaje)
                self.assertEqual(self._estado(), antes4, mensaje)
        # without fetch the error goes back to the main page, where the definition is
        for pagina in ('principal', 'particion'):
            r = self._definir(b=('fraude', 'quizas'), pagina=pagina)
            self.assertRedirects(r, PRINCIPAL, fetch_redirect_response=False)
            self.assertIn('«quizas» no es un valor de «fraude».', self._html(PRINCIPAL), pagina)

    def test_secciones_avisan_mientras_falta_la_definicion(self):
        self._armar_tabla()
        for paso in ('nada', 'solo_b'):
            if paso == 'solo_b':
                self._evento3()
            for url, ident in ((PARTICION, 'secParticion'), (BAYES, 'secProbabilidadTotal'), (BAYES, 'secBayes')):
                html = self._html(url)
                self.assertNotIn('id="cardDefinicion"', html, (paso, url))
                sec = self._seccion(html, ident)
                self.assertIn(AVISO_LINK, sec, (paso, ident))
                self.assertNotIn('<button class="btn btn-primary px-4" type="submit">Calcular</button>', sec)
                self.assertNotIn('página principal', sec)
                self.assertNotIn('de arriba', sec)
        html = self._fetch(pagina='bayes', accion='bayes')
        self.assertNotIn('id="cardDefinicion"', html)
        sec = self._seccion(html, 'secBayes')
        self.assertIn(AVISO, sec)
        self.assertIn(f'<p class="small text-danger mb-2">{AVISO}</p>', sec)  # the error, without the link
        self.assertIn(AVISO_LINK, sec)
        self.assertIsNone(self._estado())
        r = self._post(pagina='bayes', accion='bayes')
        self.assertRedirects(r, BAYES, fetch_redirect_response=False)
        self.assertEqual([str(m) for m in get_messages(r.wsgi_request)], [AVISO])
        self._definir()
        sec = self._seccion(self._html(BAYES), 'secBayes')
        self.assertNotIn(AVISO, sec)
        self.assertIn('<button class="btn btn-primary px-4" type="submit">Calcular</button>', sec)

    def test_sesiones_sin_las_claves_nuevas_funcionan(self):
        self._armar_tabla()
        sesion = self.client.session
        sesion['probabilidad_modulo3'] = {'ventas.csv': {'semilla': 7, 'pedidos': []}}
        sesion['bayes_modulo4'] = {'ventas.csv': {}}
        sesion.save()
        for url in (PRINCIPAL, PARTICION, BAYES, INFORME):
            self.assertEqual(self.client.get(url).status_code, 200, url)
        self._definir()
        self._post(pagina='bayes', accion='total')
        self.assertEqual(self._estado()['pedidos'], [{'accion': 'total', 'grafico': False}])
        self.assertEqual(self._estado3()['semilla'], 7)
        self.assertIn('P(B) directa', self._html(BAYES))


class Modulo4EventoCompartidoTests(Modulo4Base):
    """B lives in the state of 3. Conteo y Probabilidad: one event for both modules; A is never touched."""

    def setUp(self):
        super().setUp()
        self._armar_tabla()

    def test_b_definido_en_modulo4_aparece_en_modulo3_y_a_no_cambia(self):
        self._evento3()
        self._definir(b=('nivel', 'alto'), particion='tipo', orden='')
        self.assertEqual(self._estado3()['evento'],
                         {'b_columna': 'nivel', 'b_valor': 'alto', 'a_columna': 'tipo', 'a_valor': 'A'})
        card = self._seccion(self._html('/modulo-3/'), 'cardEventos')
        self.assertIn('B: «nivel» es «alto»', card)
        self.assertIn('A: «tipo» es «A»', card)

    def test_b_definido_en_modulo4_sin_a_queda_elegido_en_modulo3(self):
        self._definir()
        self.assertEqual(self._estado3()['evento'], {'b_columna': 'fraude', 'b_valor': 'si'})
        card = self._seccion(self._html('/modulo-3/'), 'cardEventos')
        select = card[card.index('name="b_columna"'):]
        self.assertIn('<option value="fraude" selected>fraude</option>', select[:select.index('</select>')])
        self.assertIn('<option value="si" selected>si</option>', card)
        # module 3 still asks for A before its calculations
        self.assertIn('Primero definí los eventos A y B', self._html('/modulo-3/eventos/'))

    def test_b_cambiado_en_modulo3_cambia_en_modulo4(self):
        self._definir()
        self._evento3(b=('tipo', 'B'), a=('fraude', 'no'))
        card = self._seccion(self._html(PRINCIPAL), 'cardDefinicion')
        self.assertIn('B: «tipo» es «B»', card)
        self.assertNotIn('id="cardDefinicion"', self._html(BAYES))
        self._post(pagina='bayes', accion='total')
        e = self._esperado(b=('tipo', 'B'))
        self.assertIn(f'P(B) directa = {int(e["es_b"].sum())} / {e["n"]} = {p4(e["es_b"].mean())}',
                      self._seccion(self._html(BAYES), 'secProbabilidadTotal'))

    def test_b_igual_a_la_columna_de_particion_pide_definir_de_nuevo(self):
        self._definir()
        self._evento3(b=('nivel', 'alto'))
        card = self._seccion(self._html(PRINCIPAL), 'cardDefinicion')
        self.assertIn('B: «nivel» es «alto»', card)
        self.assertIn('Todavía falta definir la partición.', card)
        self.assertIn(AVISO_LINK, self._seccion(self._html(PARTICION), 'secParticion'))


class Modulo4CalculosTests(Modulo4Base):

    def setUp(self):
        super().setUp()
        self._armar_tabla()
        self._definir()

    def _sec(self, url, ident):
        return self._seccion(self._html(url), ident)

    def test_particion_a_priori_verosimilitudes_y_hojas(self):
        self._post(pagina='particion', accion='particion')
        e = self._esperado()
        sec = self._sec(PARTICION, 'secParticion')
        self.assertIn(f'Filas consideradas: N = {e["n"]} (con dato en «nivel») · filas sin dato en «nivel»: 0 '
                      '(excluidas)', sec)
        self.assertIn('Mutuamente excluyentes: las 10 intersecciones Eᵢ ∩ Eⱼ (i ≠ j) están vacías → se verifica', sec)
        self.assertIn(f'Colectivamente exhaustivas: E₁ ∪ … ∪ E₅ reúne las {e["n"]} filas consideradas → se verifica',
                      sec)
        self.assertIn(f'Σ P(Eᵢ) = {p4(e["priori"].sum())}', sec)
        for c in ORDEN_O:
            self.assertIn(fila(c, int(e['conteo'][c]), p4(e['priori'][c]), int(e['nb'][c]), p4(e['veros'][c]),
                               p4(1 - e['veros'][c])), sec)
            self.assertIn(fila(f'{c} → B', p4(e['priori'][c] * e['veros'][c])), sec)
            self.assertIn(fila(f'{c} → Bᶜ', p4(e['priori'][c] * (1 - e['veros'][c]))), sec)
        suma = (e['priori'] * e['veros']).sum() + (e['priori'] * (1 - e['veros'])).sum()
        self.assertTrue(math.isclose(suma, 1))
        self.assertIn(f'Suma de las 10 hojas = {p4(suma)} → se verifica', sec)

    def test_filas_sin_dato_en_la_particion_se_excluyen_y_se_cuentan(self):
        self._definir(particion='tipo', orden='')
        self._post(pagina='particion', accion='particion')
        e = self._esperado('tipo', ['A', 'B'])
        self.assertEqual(e['excluidas'], 1)
        sec = self._sec(PARTICION, 'secParticion')
        self.assertIn(f'Filas consideradas: N = {e["n"]} (con dato en «tipo») · filas sin dato en «tipo»: 1 '
                      '(excluidas)', sec)
        for c in ('A', 'B'):
            self.assertIn(fila(c, int(e['conteo'][c]), p4(e['priori'][c]), int(e['nb'][c]), p4(e['veros'][c]),
                               p4(1 - e['veros'][c])), sec)
        self.assertIn('Suma de las 4 hojas = 1.0000 → se verifica', sec)

    def test_probabilidad_total_termino_a_termino_y_directa(self):
        for particion, orden in (('nivel', ORDEN_O), ('tipo', ['A', 'B'])):
            self._definir(particion=particion, orden=', '.join(orden))
            self._post(pagina='bayes', accion='total')
            e = self._esperado(particion, orden)
            total = (e['veros'] * e['priori']).sum()
            directa = e['es_b'].mean()
            self.assertTrue(math.isclose(total, directa))
            sec = self._sec(BAYES, 'secProbabilidadTotal')
            for c in orden:
                self.assertIn(fila(c, p4(e['veros'][c]), p4(e['priori'][c]), p4(e['veros'][c] * e['priori'][c])), sec)
            self.assertIn(fila('Total', '—', p4(e['priori'].sum()), p4(total)), sec)
            terminos = ' + '.join(f'{p4(e["veros"][c])} · {p4(e["priori"][c])}' for c in orden)
            self.assertIn(f'P(B) = {terminos} = {p4(total)}', sec)
            self.assertIn(f'P(B) directa = {int(e["es_b"].sum())} / {e["n"]} = {p4(directa)}', sec)
            self.assertIn(f'Probabilidad total = {p4(total)} · P(B) directa = {p4(directa)} → coinciden: son '
                          f'iguales salvo redondeo de punto flotante (diferencia {abs(total - directa):.2g}).', sec)

    def test_bayes_contra_crosstab_y_lectura(self):
        self._post(pagina='bayes', accion='bayes')
        e = self._esperado()
        sec = self._sec(BAYES, 'secBayes')
        self.assertEqual(re.findall(r'<th[^>]*>([^<]*)</th>', sec)[:5],
                         ['Categoría', 'P(Eᵢ)', 'P(B | Eᵢ)', 'P(Eᵢ) · P(B | Eᵢ)', 'P(Eᵢ | B)'])
        conjunta = e['priori'] * e['veros']
        for c in ORDEN_O:
            self.assertIn(fila(c, p4(e['priori'][c]), p4(e['veros'][c]), p4(conjunta[c]), p4(e['post'][c])), sec)
        self.assertIn(fila('Total', p4(e['priori'].sum()), '—', p4(conjunta.sum()), p4(e['post'].sum())), sec)
        self.assertIn("pd.crosstab(Eᵢ, B, normalize='columns'): la columna B coincide con P(Eᵢ | B) → se verifica",
                      sec)
        mayor_v = [c for c in ORDEN_O if math.isclose(e['veros'][c], e['veros'].max())]
        mayor_p = [c for c in ORDEN_O if math.isclose(e['post'][c], e['post'].max())]
        self.assertIn(f'Mayor P(B | Eᵢ): {nombres(mayor_v)} ({p4(e["veros"].max())})', sec)
        self.assertIn(f'Mayor P(Eᵢ | B): {nombres(mayor_p)} ({p4(e["post"].max())})', sec)
        # tie at the top: «alto» and «muy alto» are in both, «muy bajo» only among the posteriors
        self.assertTrue(set(mayor_v) < set(mayor_p))
        self.assertIn('En parte: hay empate en el máximo y las categorías con mayor proporción de B no son '
                      'exactamente las que aportan más casos de B', sec)
        self.assertIn('Papel de la probabilidad a priori', sec)

    def test_bayes_lectura_cuando_coinciden(self):
        self._definir(particion='tipo', orden='')
        self._post(pagina='bayes', accion='bayes')
        e = self._esperado('tipo', ['A', 'B'])
        sec = self._sec(BAYES, 'secBayes')
        mayor_v = [c for c in ('A', 'B') if math.isclose(e['veros'][c], e['veros'].max())]
        mayor_p = [c for c in ('A', 'B') if math.isclose(e['post'][c], e['post'].max())]
        self.assertEqual(set(mayor_v), set(mayor_p))
        self.assertIn('Sí: la categoría con mayor proporción de B es también la que aporta más casos de B', sec)

    def test_cada_grafico_aparece_solo_al_pedirlo_y_limpiar_lo_quita(self):
        for pagina, url, accion, ident, boton in (('particion', PARTICION, 'particion', 'secParticion',
                                                   'Diagrama de árbol'),
                                                  ('bayes', BAYES, 'bayes', 'secBayes',
                                                   'Gráfico a priori y a posteriori')):
            html = self._fetch(pagina=pagina, accion=accion)
            sec = self._seccion(html, ident)
            self.assertNotIn('<img', sec, accion)
            self.assertIn(f'<button class="btn btn-primary px-4" type="submit">{boton}</button>', sec, accion)
            self.assertIn('<button class="btn btn-cancelar btn-sm" type="submit">Limpiar</button>', sec)
            self.assertNotIn('<html', html)
            self.assertNotIn('id="cardDefinicion"', html)
            html = self._fetch(pagina=pagina, accion='grafico', objetivo=accion)
            sec = self._seccion(html, ident)
            self.assertIn(IMAGEN, sec, accion)
            self.assertNotIn(f'>{boton}</button>', sec, accion)
            self.assertTrue(next(p for p in self._estado()['pedidos'] if p['accion'] == accion)['grafico'])
            self._post(pagina=pagina, accion='quitar', objetivo=accion)
            sec = self._sec(url, ident)
            self.assertNotIn('<img', sec, accion)
            self.assertNotIn('Limpiar', sec, accion)
        self.assertEqual(self._estado()['pedidos'], [])

    def test_probabilidad_total_no_tiene_grafico_y_errores_no_cambian_el_estado(self):
        html = self._fetch(pagina='bayes', accion='grafico', objetivo='bayes')
        self.assertIn('Primero calculá el resultado.', self._seccion(html, 'secBayes'))
        html = self._fetch(pagina='bayes', accion='quitar', objetivo='total')
        self.assertIn('No hay un resultado para limpiar.', self._seccion(html, 'secProbabilidadTotal'))
        self.assertEqual(self._estado()['pedidos'], [])
        self._post(pagina='bayes', accion='total')
        antes = self._estado()
        html = self._fetch(pagina='bayes', accion='grafico', objetivo='total')
        self.assertIn('Este resultado no tiene gráfico.', self._seccion(html, 'secProbabilidadTotal'))
        self.assertNotIn('Gráfico', self._seccion(html, 'secProbabilidadTotal'))
        self.assertEqual(self._estado(), antes)
        # same request twice: one card
        self._post(pagina='bayes', accion='total')
        self.assertEqual(self._estado(), antes)

    def test_pagina_usa_fetch_en_el_lugar(self):
        html = self._html(BAYES)
        self.assertIn("headers: {'X-Requested-With': 'fetch'}", html)
        self.assertIn('window.scrollTo(0, y)', html)
        self.assertIn('id="zonaModulo4"', html)
        r = self._post(pagina='bayes', accion='total')
        self.assertRedirects(r, BAYES, fetch_redirect_response=False)
        html = self._fetch(pagina='particion', accion='particion')
        self.assertNotIn('id="secBayes"', html)  # only this page's sections


class Modulo4BayesFuncionTests(TestCase):

    def test_lectura_cuando_no_coinciden(self):
        # 'b' has the higher share of B (1 of 2) but 'a' contributes more cases of B (2 of 8 rows)
        from analisis.services.unidad4_probabilidad import calcular_bayes
        df = pd.DataFrame({'g': ['a'] * 8 + ['b'] * 2, 'x': ['si', 'si'] + ['no'] * 6 + ['si', 'no']})
        datos = calcular_bayes(df, {'b_columna': 'x', 'b_valor': 'si'}, {'columna': 'g', 'orden': ['a', 'b']})
        lectura = next(b for b in datos['bloques'] if b['titulo'] == 'Lectura')['lineas']
        self.assertEqual(lectura[:3], [
            'Mayor P(B | Eᵢ): «b» (0.5000)', 'Mayor P(Eᵢ | B): «a» (0.6667)',
            'No: la categoría con mayor proporción de B no coincide con la que aporta más casos de B, porque '
            'P(Eᵢ | B) también depende del peso de cada categoría en la población, P(Eᵢ).'])

    def test_listas_y_series(self):
        priori, veros = [0.5, 0.3, 0.2], [0.1, 0.4, 0.5]
        conjunta = [p * v for p, v in zip(priori, veros)]
        esperado = [c / sum(conjunta) for c in conjunta]
        resultado = bayes(priori, veros)
        self.assertIsInstance(resultado, list)
        for r, x in zip(resultado, esperado):
            self.assertAlmostEqual(r, x)
        serie = bayes(pd.Series(priori, index=['a', 'b', 'c']), pd.Series(veros, index=['a', 'b', 'c']))
        self.assertIsInstance(serie, pd.Series)
        self.assertEqual(list(serie.index), ['a', 'b', 'c'])
        self.assertAlmostEqual(serie.sum(), 1)
        self.assertAlmostEqual(serie['c'], esperado[2])

    def test_errores_claros(self):
        casos = ((([0.5, 0.5], [0.1]), 'Las probabilidades a priori y las verosimilitudes deben tener la misma '
                                       'cantidad de valores (2 y 1).'),
                 (([], []), 'Se necesita al menos una categoría.'),
                 (([0.5, 0.5], [0, 0]), 'La probabilidad total P(B) es 0: B no ocurre en ninguna categoría, '
                                        'no se puede aplicar el teorema de Bayes.'),
                 (([0.5, 1.5], [0.1, 0.2]), 'Cada probabilidad debe estar entre 0 y 1.'),
                 (([0.5, 0.5], [0.1, -0.2]), 'Cada probabilidad debe estar entre 0 y 1.'))
        for (priori, veros), mensaje in casos:
            with self.assertRaises(ValueError) as error:
                bayes(priori, veros)
            self.assertEqual(str(error.exception), mensaje)


class Modulo4InformeTests(Modulo4Base):

    def test_informe_sin_tabla_vuelve_al_modulo(self):
        self.assertRedirects(self.client.get(INFORME), PRINCIPAL, fetch_redirect_response=False)

    def test_informe_sin_resultados_lo_avisa(self):
        self._armar_tabla()
        html = self._html(INFORME)
        self.assertIn('Informe de Probabilidad y Teorema de Bayes', html)
        self.assertIn('Todavía no hay resultados trabajados en 4. Probabilidad y Teorema de Bayes', html)
        self.assertIn('onclick="window.print()">Descargar PDF</button>', html)
        self.assertIn('@media print', html)
        self.assertIn('Sin evento B ni partición definidos.', html)
        self.assertNotIn('<img', html)

    def test_informe_recoge_definicion_resultados_y_graficos(self):
        self._armar_tabla()
        self._definir()
        for pagina, accion in (('particion', 'particion'), ('bayes', 'total'), ('bayes', 'bayes')):
            self._post(pagina=pagina, accion=accion)
        html = self._html(INFORME)
        self.assertNotIn('<img', html)
        for ident in ('infDefinicion', 'infParticion', 'infProbabilidadTotal', 'infBayes'):
            self.assertIn(f'id="{ident}"', html)
        self.assertIn('B: «fraude» es «si»', html)
        self.assertIn('Partición: «nivel»', html)
        self.assertNotIn('Todavía no hay resultados', html)
        self.assertNotIn('Limpiar', html)
        self.assertNotIn('<form', html)
        self.assertEqual(re.findall(r'<span class="numero">([^<]*)</span>', html), ['Ω', '1', '2', '3'])
        e = self._esperado()
        self.assertIn(fila('muy alto', p4(e['priori']['muy alto']), p4(e['veros']['muy alto']),
                           p4(e['priori']['muy alto'] * e['veros']['muy alto']), p4(e['post']['muy alto'])), html)
        for pagina, accion in (('particion', 'particion'), ('bayes', 'bayes')):
            self._post(pagina=pagina, accion='grafico', objetivo=accion)
        self.assertEqual(self._html(INFORME).count(IMAGEN), 2)

    def test_textos_profesionales_sin_numeracion_ni_referencias_academicas(self):
        self._armar_tabla()
        self._definir()
        for pagina, accion in (('particion', 'particion'), ('bayes', 'total'), ('bayes', 'bayes')):
            self._post(pagina=pagina, accion=accion)
        for url in (PRINCIPAL, PARTICION, BAYES, INFORME):
            html = self._html(url)
            self.assertEqual(textos_no_profesionales(html), [], url)
            for palabra in ('roles', ' rol ', 'rol:', 'página principal', 'de arriba'):
                self.assertNotIn(palabra, html.lower(), url)
        descripciones = {
            PARTICION: 'Categorías E₁ … Eₖ de la columna de partición, verificación de que son mutuamente excluyentes '
                       'y exhaustivas, probabilidades a priori P(Eᵢ), verosimilitudes P(B | Eᵢ) y diagrama de árbol.',
            BAYES: 'Probabilidad total de B término a término, comparada con el cálculo directo, y probabilidades a '
                   'posteriori P(Eᵢ | B) con el teorema de Bayes.'}
        for url, texto in descripciones.items():
            self.assertIn(f'<p class="small text-muted mb-3">{texto}</p>', self._html(url), url)
        titulos = {PRINCIPAL: ('Definición', 'Tabla de trabajo'),
                   PARTICION: ('Partición, probabilidades a priori y verosimilitudes',),
                   BAYES: ('Probabilidad total', 'Teorema de Bayes')}
        for url, esperados in titulos.items():
            self.assertEqual(re.findall(r'<h3 class="h5 mb-0 fw-normal">([^<]*)</h3>', self._html(url)),
                             list(esperados), url)
        self.assertIn('<p class="etiqueta fw-semibold mb-2">Estadística · Análisis de datos</p>', self._html(INFORME))
