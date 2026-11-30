"""3. Conteo y Probabilidad over the work table of 1. Preparación (the same one 2. Descriptiva uses).

Main page: work table, events A and B chosen with selectors, the seed and Exportar Informe. Submenu pages:
Descriptiva complementaria (TFI Part 2 topics 2. Descriptiva lacks), Eventos y contingencia (TFI 3.1, 3.2)
and Conteo y simulación (TFI 3.3, 3.4). Every expected value is computed here with pandas, math, numpy or
scipy on the same data read back from the file.
"""
import json
import math
import os
import re
import shutil
import tempfile
from unittest import mock

import numpy as np
import pandas as pd
from django.test import TestCase
from scipy import stats

from analisis.services import data_loader
from analisis.tests import df_ejemplo, ORDEN_O, textos_no_profesionales

PRINCIPAL, DESCRIPTIVA, EVENTOS, CONTEO = '/modulo-3/', '/modulo-3/descriptiva/', '/modulo-3/eventos/', '/modulo-3/conteo/'
INFORME, CALCULAR = '/modulo-3/informe/', '/modulo-3/calcular/'
IMAGEN = '<img class="img-fluid" src="data:image/png;base64,'
AVISO_EVENTOS = 'Primero definí los eventos A y B'


def fila(*celdas):
    """A result-table row as the module renders it: first cell plain, the rest right-aligned."""
    return '<tr><td>{}</td>{}</tr>'.format(celdas[0], ''.join(f'<td class="text-end">{c}</td>' for c in celdas[1:]))


def num(x):
    return f'{x:,.2f}'


class Modulo3Base(TestCase):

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
        return self.client.post(CALCULAR, datos, HTTP_X_REQUESTED_WITH='fetch')

    def _evento(self, b=('fraude', 'si'), a=('tipo', 'A')):
        return self._post(pagina='principal', accion='evento', b_columna=b[0], b_valor=b[1],
                          a_columna=a[0], a_valor=a[1])

    def _html(self, url=PRINCIPAL):
        return self.client.get(url).content.decode()

    def _seccion(self, html, ident):
        inicio = html.index(f'id="{ident}"')
        return html[inicio:html.index(f'<!-- fin {ident} -->', inicio)]

    def _estado(self):
        return self.client.session.get('probabilidad_modulo3', {}).get('ventas.csv')

    def _conjuntos(self):
        df = self._pob()
        omega = set(df.index)
        b = set(df.index[df['fraude'] == 'si'])
        a = set(df.index[df['tipo'] == 'A'])
        return df, omega, a, b


class Modulo3MenuYPrincipalTests(Modulo3Base):

    def _links_menu(self, html):
        menu = html[html.index('<ul class="nav flex-column">'):]
        menu = menu[:menu.index('</ul>')]
        return re.findall(r'<a class="([^"]*)" href="([^"]*)">([^<]*)</a>', menu)

    def test_menu_lateral_con_submenu(self):
        self._armar_tabla()
        esperado = [(PRINCIPAL, '3. Conteo y Probabilidad'), (DESCRIPTIVA, 'Descriptiva complementaria'),
                    (EVENTOS, 'Eventos y contingencia'), (CONTEO, 'Conteo y simulación')]
        for url, activo in esperado:
            links = self._links_menu(self._html(url))
            textos = [t for _c, _h, t in links]
            i = textos.index('3. Conteo y Probabilidad')
            self.assertEqual([(h, t) for _c, h, t in links[i:i + 4]], esperado, url)
            for j in (1, 2, 3):
                self.assertIn('nav-sub', links[i + j][0].split())
            self.assertEqual([t for c, _h, t in links if 'active' in c.split()], [activo], url)
        self.assertNotIn('3. Probabilidad<', self._html())

    def test_sin_tabla_de_trabajo_pide_armarla_en_preparacion(self):
        for url in (PRINCIPAL, DESCRIPTIVA, EVENTOS, CONTEO):
            html = self._html(url)
            self.assertIn('Armá la tabla de trabajo en 1. Preparación', html, url)
            self.assertIn('href="/modulo-1/"', html, url)
            for ident in ('cardEventos', 'cardSemilla', 'secProporcionB', 'secConjuntos', 'secConteo'):
                self.assertNotIn(f'id="{ident}"', html, url)
        r = self._post(pagina='conteo', accion='conteo')
        self.assertRedirects(r, CONTEO, fetch_redirect_response=False)
        self.assertIsNone(self._estado())

    def test_principal_usa_la_tabla_de_trabajo_y_exporta(self):
        self._armar_tabla(('monto', 'tipo', 'fraude', 'sucursal'))
        html = self._html()
        self.assertIn('<h2 class="h4 fw-normal mb-1">3. Conteo y Probabilidad</h2>', html)
        self.assertIn('n = 31 registros · 4 atributos activos', html)
        tabla = self._seccion(html, 'cardTablaModulo3')
        cabecera = tabla[:tabla.index('</thead>')]
        self.assertEqual(re.findall(r'<th>([^<]*)', cabecera), ['monto', 'tipo', 'fraude', 'sucursal'])
        self.assertIn('<a class="btn btn-primary px-4" id="btnExportarInforme" href="/modulo-3/informe/" '
                      'target="_blank" rel="noopener">Exportar Informe</a>', html)
        for palabra in ('roles', ' rol ', 'rol:'):
            self.assertNotIn(palabra, html.lower())

    def test_selectores_de_eventos_ofrecen_columnas_categoricas_y_sus_valores(self):
        self._armar_tabla()
        card = self._seccion(self._html(), 'cardEventos')
        for campo in ('b_columna', 'a_columna'):
            select = card[card.index(f'name="{campo}"'):]
            select = select[:select.index('</select>')]
            # monto has a different value in almost every row: not an event column
            self.assertEqual(re.findall(r'<option value="([^"]*)"', select),
                             ['items', 'tipo', 'nivel', 'fraude', 'sucursal'], campo)
        valores = json.loads(re.search(r'<script id="categoriasEvento" type="application/json">(.*?)</script>',
                                       card, re.S).group(1))
        self.assertEqual(valores['fraude'], ['no', 'si'])
        self.assertEqual(valores['tipo'], ['A', 'B'])
        self.assertEqual(valores['items'], ['-9', '0', '1', '2', '3', '4', '5', '6'])
        self.assertIn('El experimento es elegir al azar una fila de la tabla de trabajo', card)

    def test_definir_eventos_se_guarda_y_se_explica(self):
        self._armar_tabla()
        r = self._evento()
        self.assertRedirects(r, PRINCIPAL, fetch_redirect_response=False)
        self.assertEqual(self._estado()['evento'],
                         {'b_columna': 'fraude', 'b_valor': 'si', 'a_columna': 'tipo', 'a_valor': 'A'})
        card = self._seccion(self._html(), 'cardEventos')
        self.assertIn('B: «fraude» es «si»', card)
        self.assertIn('A: «tipo» es «A»', card)
        self.assertIn('<option value="si" selected>si</option>', card)
        self.assertIn('<option value="A" selected>A</option>', card)

    def test_eventos_invalidos_no_cambian_lo_guardado(self):
        self._armar_tabla(('monto', 'tipo', 'fraude'))
        self._evento()
        antes = self._estado()
        casos = (((('fraude', 'quizas'), ('tipo', 'A')), '«quizas» no es un valor de «fraude».'),
                 ((('monto', '11.5'), ('tipo', 'A')), '«monto» tiene demasiados valores distintos'),
                 ((('nivel', 'bajo'), ('tipo', 'A')), 'La columna «nivel» no está en la tabla de trabajo.'),
                 ((('fraude', 'si'), ('tipo', '')), 'Elegí la columna y el valor del evento A.'))
        for (b, a), mensaje in casos:
            r = self._evento(b, a)
            self.assertIn(mensaje, self.client.get(r.url).content.decode())
            self.assertEqual(self._estado(), antes, mensaje)

    def test_secciones_que_usan_eventos_avisan_hasta_definirlos(self):
        self._armar_tabla()
        for url, ident in ((DESCRIPTIVA, 'secProporcionB'), (EVENTOS, 'secConjuntos'), (EVENTOS, 'secCondicional'),
                           (CONTEO, 'secConteo'), (CONTEO, 'secSimulacion')):
            sec = self._seccion(self._html(url), ident)
            self.assertIn(AVISO_EVENTOS, sec, ident)
            self.assertNotIn('<button class="btn btn-primary px-4" type="submit">Calcular</button>', sec, ident)
        html = self._fetch(pagina='eventos', accion='conjuntos').content.decode()
        self.assertIn(AVISO_EVENTOS, self._seccion(html, 'secConjuntos'))
        self.assertIsNone(self._estado())


class Modulo3SemillaTests(Modulo3Base):

    def test_semilla_por_defecto_y_su_explicacion(self):
        self._armar_tabla()
        card = self._seccion(self._html(), 'cardSemilla')
        self.assertIn('Semilla', card)
        self.assertIn('name="semilla" value="12345"', card)
        self.assertIn('<p class="small text-muted mb-3">Semilla: número fijo que hace reproducibles las simulaciones '
                      '(la misma semilla repite exactamente los resultados). La simulación con reposición sortea '
                      'filas con <code>rng = np.random.default_rng(semilla)</code>. Si no la cambiás se usa 12345.</p>',
                      card)
        self.assertNotIn('legajo', card)

    def test_guardar_semilla_y_rechazar_invalidas(self):
        self._armar_tabla()
        self._post(pagina='principal', accion='semilla', semilla='2024')
        self.assertEqual(self._estado()['semilla'], 2024)
        self.assertIn('name="semilla" value="2024"', self._html())
        for malo in ('abc', '-3', '1.5', ''):
            r = self._post(pagina='principal', accion='semilla', semilla=malo)
            self.assertIn('La semilla debe ser un número entero mayor o igual a 0.',
                          self.client.get(r.url).content.decode(), malo)
            self.assertEqual(self._estado()['semilla'], 2024, malo)

    def _simulacion(self):
        # the csrf token is masked differently on every render: leave it out of the comparison
        sec = self._seccion(self._html(CONTEO), 'secSimulacion')
        return re.sub(r'<input type="hidden" name="csrfmiddlewaretoken" value="[^"]*">', '', sec)

    def test_misma_semilla_mismos_resultados(self):
        self._armar_tabla()
        self._evento()
        self._post(pagina='principal', accion='semilla', semilla='2024')
        self._post(pagina='conteo', accion='simulacion')
        df, omega, a, b = self._conjuntos()
        rng = np.random.default_rng(2024)
        extracciones = rng.choice(df.index.to_numpy(), size=10000, replace=True)
        en_b = np.isin(extracciones, list(b))
        en_a = np.isin(extracciones, list(a))
        primera = self._simulacion()
        self.assertIn(f'P(B) estimada = {en_b.mean():.4f} · exacta = {len(b) / len(omega):.4f}', primera)
        self.assertIn(f'P(B | A) estimada = {en_b[en_a].mean():.4f} ({int(en_a.sum())} extracciones en A) · '
                      f'exacta = {len(a & b) / len(a):.4f}', primera)
        self.assertIn('rng = np.random.default_rng(2024)', primera)
        # Limpiar and calculate again with the same seed: identical results
        self._post(pagina='conteo', accion='quitar', objetivo='simulacion')
        self.assertNotIn('P(B) estimada', self._simulacion())
        self._post(pagina='conteo', accion='simulacion')
        self.assertEqual(self._simulacion(), primera)
        # another seed draws other rows
        self._post(pagina='principal', accion='semilla', semilla='7')
        otra = np.random.default_rng(7).choice(df.index.to_numpy(), size=10000, replace=True)
        self.assertIn(f'P(B) estimada = {np.isin(otra, list(b)).mean():.4f}', self._simulacion())
        self.assertNotEqual(self._simulacion(), primera)


class Modulo3DescriptivaTests(Modulo3Base):
    """TFI Part 2 topics 2. Descriptiva lacks, each with its chart on a button."""

    def setUp(self):
        super().setUp()
        self._armar_tabla()

    def _sec(self, ident):
        return self._seccion(self._html(DESCRIPTIVA), ident)

    def test_proporcion_de_b_en_la_poblacion_y_por_grupo(self):
        self._evento()
        self._post(pagina='descriptiva', accion='proporcion', columna='tipo')
        self._post(pagina='descriptiva', accion='proporcion', columna='nivel')
        df = self._pob()
        es_b = df['fraude'].eq('si')
        sec = self._sec('secProporcionB')
        self.assertIn(f'P(B) = {int(es_b.sum())} / {len(df)} = {es_b.mean():.4f}', sec)
        for col in ('tipo', 'nivel'):
            for cat, grupo in es_b.groupby(df[col]):
                self.assertIn(fila(cat, len(grupo), int(grupo.sum()), f'{grupo.mean():.4f}'), sec)

    def test_frecuencias_acumuladas_en_el_orden_de_la_escala(self):
        self._post(pagina='descriptiva', accion='acumuladas', columna='nivel', opcion=', '.join(ORDEN_O))
        fi = self._pob()['nivel'].value_counts().reindex(ORDEN_O)
        hi = fi / fi.sum()
        sec = self._sec('secAcumuladas')
        filas = [fila(c, int(fi[c]), f'{hi[c]:.4f}', int(fi.cumsum()[c]), f'{hi.cumsum()[c]:.4f}') for c in ORDEN_O]
        self.assertIn(''.join(filas), sec)
        # without an order: numbers ascending
        self._post(pagina='descriptiva', accion='acumuladas', columna='items', opcion='')
        fi = self._pob()['items'].value_counts().sort_index()
        self.assertIn(fila(-9, 1, f'{1 / 31:.4f}', 1, f'{1 / 31:.4f}'), self._sec('secAcumuladas'))
        self.assertIn(fila(6, int(fi[6]), f'{fi[6] / 31:.4f}', 31, '1.0000'), self._sec('secAcumuladas'))

    def test_orden_invalido_no_guarda(self):
        for orden, mensaje in (('bajo, medio', 'Falta «alto» en el orden'), ('bajo, bajo, medio, alto, muy alto, muy bajo',
                                                                       '«bajo» está repetida'),
                               ('bajo, medio, alto, muy alto, muy bajo, enorme', '«enorme» no es una categoría de «nivel»')):
            html = self._fetch(pagina='descriptiva', accion='acumuladas', columna='nivel', opcion=orden).content.decode()
            self.assertIn(mensaje, self._seccion(html, 'secAcumuladas'), orden)
        self.assertIsNone(self._estado())

    def _sturges(self):
        x = self._pob()['monto'].dropna()
        n = len(x)
        k_raw = 1 + 3.322 * math.log10(n)
        k = math.ceil(k_raw)
        amplitud = (x.max() - x.min()) / k
        limites = [x.min() + i * amplitud for i in range(k)] + [x.max()]
        tabla = pd.cut(x, bins=limites, include_lowest=True).value_counts(sort=False)
        return n, k_raw, k, amplitud, limites, tabla

    def test_tabla_de_sturges_con_pd_cut(self):
        self._post(pagina='descriptiva', accion='sturges', columna='monto')
        n, k_raw, k, amplitud, limites, tabla = self._sturges()
        sec = self._sec('secSturges')
        self.assertIn(f'k = 1 + 3,322 · log10({n}) = {k_raw:.2f} → k = {k} clases', sec)
        self.assertIn(f'Amplitud = (máximo − mínimo) / k = {num(amplitud)}', sec)
        fi = tabla.tolist()
        acumulada = np.cumsum(fi)
        for i, f in enumerate(fi):
            etiqueta = ('[' if i == 0 else '(') + f'{num(limites[i])}, {num(limites[i + 1])}]'
            self.assertIn(fila(etiqueta, f, f'{f / n:.4f}', int(acumulada[i])), sec)

    def test_medidas_de_x_poblacionales(self):
        self._post(pagina='descriptiva', accion='medidas_x', columna='monto')
        x = self._pob()['monto'].dropna()
        q1, q2, q3 = x.quantile(0.25), x.quantile(0.5), x.quantile(0.75)
        ric = q3 - q1
        fuera = int(((x < q1 - 1.5 * ric) | (x > q3 + 1.5 * ric)).sum())
        sec = self._sec('secMedidasX')
        for linea in (f'Media: {num(x.mean())}', f'Mediana: {num(x.median())}', f'Moda: {num(x.mode()[0])}',
                      f'Q1 (25 %): {num(q1)}', f'Q2 (50 %): {num(q2)}', f'Q3 (75 %): {num(q3)}',
                      f'Percentil 10: {num(x.quantile(0.1))}', f'Percentil 90: {num(x.quantile(0.9))}',
                      f'Rango: {num(x.max() - x.min())}', f'Rango intercuartílico (RIC = Q3 − Q1): {num(ric)}',
                      f'Varianza poblacional (ddof=0): {num(x.var(ddof=0))}',
                      f'Desvío estándar poblacional (ddof=0): {num(x.std(ddof=0))}',
                      f'Coeficiente de variación (ddof=0): {x.std(ddof=0) / x.mean() * 100:.2f}%',
                      f'Coeficiente de asimetría (scipy.stats.skew): {stats.skew(x):.4f}',
                      f'Q1 − 1,5 · RIC = {num(q1 - 1.5 * ric)} · Q3 + 1,5 · RIC = {num(q3 + 1.5 * ric)}',
                      f'Casos fuera de los límites: {fuera} de {len(x)} ({fuera / len(x) * 100:.2f}%)'):
            self.assertIn(linea, sec)
        self.assertEqual(fuera, 1)
        self.assertIn('Asimetría positiva', sec)
        self.assertIn('la media es mayor que la mediana', sec)

    def test_diferencia_entre_grupos_con_media_y_mediana(self):
        self._post(pagina='descriptiva', accion='diferencia', columna='monto', opcion='tipo')
        df = self._pob()
        g = df.dropna(subset=['tipo']).groupby('tipo')['monto']
        medias, medianas = g.mean(), g.median()
        sec = self._sec('secDiferenciaGrupos')
        for cat in medias.index:
            self.assertIn(fila(cat, int(g.count()[cat]), num(medias[cat]), num(medianas[cat])), sec)
        for nombre, serie in (('la media', medias), ('la mediana', medianas)):
            mayor, menor = serie.idxmax(), serie.idxmin()
            d = serie[mayor] - serie[menor]
            self.assertIn(f'Con {nombre}: {mayor} − {menor} = {num(d)} unidades de «monto» '
                          f'({d / serie[menor] * 100:.2f}% respecto de {menor})', sec)

    def test_contingencia_con_totales_y_porcentajes_por_columna(self):
        self._post(pagina='descriptiva', accion='contingencia', columna='nivel', opcion='tipo')
        df = self._pob().dropna(subset=['tipo'])
        abs_ = pd.crosstab(df['nivel'], df['tipo'], margins=True, margins_name='Total')
        pct = pd.crosstab(df['nivel'], df['tipo'], margins=True, margins_name='Total', normalize='columns') * 100
        sec = self._sec('secContingencia')
        for cat, f in abs_.iterrows():
            self.assertIn(fila(cat, *[int(v) for v in f]), sec)
        for cat, f in pct.iterrows():
            self.assertIn(fila(cat, *[f'{v:.2f}%' for v in f]), sec)

    def test_valida_tipos_de_columna_y_no_guarda_errores(self):
        self._evento()
        casos = (('proporcion', 'monto', '', 'secProporcionB', '«monto» no es una columna categórica para agrupar.'),
                 ('sturges', 'tipo', '', 'secSturges', '«tipo» no es una columna numérica'),
                 ('medidas_x', 'fraude', '', 'secMedidasX', '«fraude» no es una columna numérica'),
                 ('diferencia', 'monto', 'monto', 'secDiferenciaGrupos', '«monto» no es una columna categórica'),
                 ('diferencia', 'tipo', 'nivel', 'secDiferenciaGrupos', '«tipo» no es una columna numérica'),
                 ('contingencia', 'nivel', 'nivel', 'secContingencia', 'Elegí dos columnas distintas.'),
                 ('contingencia', 'monto', 'tipo', 'secContingencia', '«monto» no es una columna categórica'),
                 ('acumuladas', 'monto', '', 'secAcumuladas', '«monto» tiene demasiados valores distintos'),
                 ('sturges', 'inexistente', '', 'secSturges', 'La columna «inexistente» no está en la tabla de trabajo.'))
        antes = self._estado()
        for accion, columna, opcion, ident, mensaje in casos:
            html = self._fetch(pagina='descriptiva', accion=accion, columna=columna, opcion=opcion).content.decode()
            self.assertIn(mensaje, self._seccion(html, ident), accion)
            self.assertEqual(self._estado(), antes, accion)

    def test_cada_grafico_aparece_solo_al_pedirlo_y_limpiar_lo_quita(self):
        self._evento()
        pedidos = (('proporcion', 'tipo', '', 'secProporcionB', 'Gráfico de barras'),
                   ('acumuladas', 'nivel', ', '.join(ORDEN_O), 'secAcumuladas', 'Gráfico de barras'),
                   ('sturges', 'monto', '', 'secSturges', 'Histograma'),
                   ('medidas_x', 'monto', '', 'secMedidasX', 'Diagrama de caja'),
                   ('diferencia', 'monto', 'tipo', 'secDiferenciaGrupos', 'Diagramas de caja comparativos'),
                   ('contingencia', 'nivel', 'tipo', 'secContingencia', 'Gráfico de barras agrupadas'))
        for accion, columna, opcion, ident, boton in pedidos:
            html = self._fetch(pagina='descriptiva', accion=accion, columna=columna, opcion=opcion).content.decode()
            sec = self._seccion(html, ident)
            self.assertNotIn('<img', sec, accion)
            self.assertIn(f'<button class="btn btn-primary px-4" type="submit">{boton}</button>', sec, accion)
            guardado = self._estado()['pedidos'][-1]
            self.assertFalse(guardado['grafico'])
            html = self._fetch(pagina='descriptiva', accion='grafico', objetivo=accion, columna=columna,
                               opcion=guardado['opcion']).content.decode()
            sec = self._seccion(html, ident)
            self.assertIn(IMAGEN, sec, accion)
            self.assertNotIn(f'>{boton}</button>', sec, accion)
            self.assertIn('<button class="btn btn-cancelar btn-sm" type="submit">Limpiar</button>', sec)
        self.assertNotIn('<html', html)
        self.assertNotIn('id="secConjuntos"', html)  # only this page's sections
        # Limpiar removes the card and its chart
        for accion, columna, _opcion, ident, _boton in pedidos:
            guardado = next(p for p in self._estado()['pedidos'] if p['accion'] == accion)
            self._post(pagina='descriptiva', accion='quitar', objetivo=accion, columna=columna,
                       opcion=guardado['opcion'])
            self.assertNotIn('<img', self._sec(ident), accion)
        self.assertEqual(self._estado()['pedidos'], [])

    def test_escala_conserva_su_mensaje_tras_compartir_el_orden_con_el_modulo4(self):
        html = self._fetch(pagina='descriptiva', accion='acumuladas', columna='monto', opcion='').content.decode()
        self.assertIn('«monto» tiene demasiados valores distintos para una tabla por escala',
                      self._seccion(html, 'secAcumuladas'))
        self.assertIsNone(self._estado())

    def test_limpiar_algo_inexistente_avisa_y_no_cambia(self):
        html = self._fetch(pagina='descriptiva', accion='quitar', objetivo='sturges', columna='monto').content.decode()
        self.assertIn('No hay un resultado para limpiar.', self._seccion(html, 'secSturges'))
        self.assertIsNone(self._estado())

    def test_pagina_usa_fetch_en_el_lugar(self):
        html = self._html(DESCRIPTIVA)
        self.assertIn("headers: {'X-Requested-With': 'fetch'}", html)
        self.assertIn('window.scrollTo(0, y)', html)
        self.assertIn('id="zonaModulo3"', html)
        r = self._post(pagina='descriptiva', accion='sturges', columna='monto')
        self.assertRedirects(r, DESCRIPTIVA, fetch_redirect_response=False)


class Modulo3ParteTresTests(Modulo3Base):
    """TFI Part 3: sets, contingency G × B, counting without replacement and simulation."""

    def setUp(self):
        super().setUp()
        self._armar_tabla()
        self._evento()

    def test_conjuntos_y_probabilidades_con_operaciones_de_set(self):
        self._post(pagina='eventos', accion='conjuntos')
        _df, omega, a, b = self._conjuntos()
        n = len(omega)
        sec = self._seccion(self._html(EVENTOS), 'secConjuntos')
        for evento, operacion, conjunto in (('B', 'B', b), ('A', 'A', a), ('A ∩ B', 'A &amp; B', a & b),
                                            ('A ∪ B', 'A | B', a | b), ('Bᶜ', 'omega - B', omega - b),
                                            ('A − B', 'A - B', a - b)):
            self.assertIn(fila(f'P({evento})', operacion, f'{len(conjunto)} / {n}', f'{len(conjunto) / n:.4f}'),
                          sec)
        pa, pb, pab = len(a) / n, len(b) / n, len(a & b) / n
        self.assertIn(f'P(A ∪ B) = P(A) + P(B) − P(A ∩ B): {len(a | b) / n:.4f} = {pa:.4f} + {pb:.4f} − {pab:.4f}'
                      ' → se verifica', sec)
        self.assertIn(f'(A ∪ B)ᶜ = Aᶜ ∩ Bᶜ: {len(omega - (a | b))} = {len((omega - a) & (omega - b))} filas'
                      ' → se verifica', sec)

    def test_contingencia_g_por_b_y_condicionales(self):
        self._post(pagina='eventos', accion='condicional')
        df, omega, a, b = self._conjuntos()
        n = len(omega)
        marca = np.where(df['fraude'].eq('si'), 'B', 'Bᶜ')
        sec = self._seccion(self._html(EVENTOS), 'secCondicional')
        absolutas = pd.crosstab(df['tipo'], marca, margins=True, margins_name='Total')
        for cat, f in absolutas.iterrows():
            self.assertIn(fila(cat, *[int(v) for v in f]), sec)
        for normalize in (True, 'index', 'columns'):
            tabla = pd.crosstab(df['tipo'], marca, margins=True, margins_name='Total', normalize=normalize)
            for cat, f in tabla.iterrows():
                self.assertIn(fila(cat, *[f'{v:.4f}' for v in f]), sec, normalize)
        no_a = omega - a
        p_b_a, p_b_noa, p_a_b = len(a & b) / len(a), len(no_a & b) / len(no_a), len(a & b) / len(b)
        self.assertIn(f'P(B | A) = |A ∩ B| / |A| = {len(a & b)} / {len(a)} = {p_b_a:.4f}', sec)
        self.assertIn(f'P(B | Aᶜ) = |Aᶜ ∩ B| / |Aᶜ| = {len(no_a & b)} / {len(no_a)} = {p_b_noa:.4f}', sec)
        self.assertIn(f'P(A | B) = |A ∩ B| / |B| = {len(a & b)} / {len(b)} = {p_a_b:.4f}', sec)
        self.assertIn(f'P(B | A) = {p_b_a:.4f} frente a P(B) = {len(b) / n:.4f}', sec)
        self.assertIn(f'P(A ∩ B) = {len(a & b) / n:.4f} frente a P(A) · P(B) = {len(a) / n * len(b) / n:.4f}', sec)
        self.assertIn('A y B no son independientes', sec)

    def test_conteo_sin_reposicion_con_math_comb(self):
        self._post(pagina='conteo', accion='conteo')
        _df, omega, _a, b = self._conjuntos()
        n, k = len(omega), len(b)
        sec = self._seccion(self._html(CONTEO), 'secConteo')
        for m in (2, 5):
            self.assertIn(f'|Ω| = C({n}, {m}) = {math.comb(n, m)}', sec)
            p = 1 - math.comb(n - k, m) / math.comb(n, m)
            self.assertIn(f'P(al menos un B) = 1 − C({n - k}, {m}) / C({n}, {m}) = {p:.4f}', sec)

    def test_grafico_de_convergencia_solo_al_pedirlo(self):
        html = self._fetch(pagina='conteo', accion='simulacion').content.decode()
        sec = self._seccion(html, 'secSimulacion')
        self.assertNotIn('<img', sec)
        self.assertIn('<button class="btn btn-primary px-4" type="submit">Gráfico de convergencia</button>', sec)
        self.assertIn('Extracciones con reposición: 10000', sec)
        html = self._fetch(pagina='conteo', accion='grafico', objetivo='simulacion').content.decode()
        self.assertIn(IMAGEN, self._seccion(html, 'secSimulacion'))
        self.assertTrue(self._estado()['pedidos'][0]['grafico'])

    def test_secciones_sin_grafico_no_lo_ofrecen(self):
        self._post(pagina='eventos', accion='conjuntos')
        r = self._fetch(pagina='eventos', accion='grafico', objetivo='conjuntos')
        self.assertIn('Este resultado no tiene gráfico.', self._seccion(r.content.decode(), 'secConjuntos'))
        self.assertFalse(self._estado()['pedidos'][0]['grafico'])


class Modulo3InformeTests(Modulo3Base):

    PEDIDOS = (('descriptiva', 'proporcion', 'tipo', ''), ('descriptiva', 'acumuladas', 'nivel', ', '.join(ORDEN_O)),
               ('descriptiva', 'sturges', 'monto', ''), ('descriptiva', 'medidas_x', 'monto', ''),
               ('descriptiva', 'diferencia', 'monto', 'tipo'), ('descriptiva', 'contingencia', 'nivel', 'tipo'),
               ('eventos', 'conjuntos', '', ''), ('eventos', 'condicional', '', ''),
               ('conteo', 'conteo', '', ''), ('conteo', 'simulacion', '', ''))

    def test_textos_profesionales_sin_numeracion_ni_referencias_academicas(self):
        self._armar_tabla()
        self._evento()
        for pagina, accion, columna, opcion in self.PEDIDOS:
            self._post(pagina=pagina, accion=accion, columna=columna, opcion=opcion)
        self.assertEqual(len(self._estado()['pedidos']), 10)
        for url in (PRINCIPAL, DESCRIPTIVA, EVENTOS, CONTEO, INFORME):
            self.assertEqual(textos_no_profesionales(self._html(url)), [], url)
        descripciones = {
            DESCRIPTIVA: 'Proporciones, frecuencias acumuladas, tablas por clases, medidas de posición y dispersión, '
                         'diferencias entre grupos y tablas de contingencia. Cada gráfico se genera con su botón.',
            EVENTOS: 'Probabilidades de los eventos A y B como conjuntos, tablas de contingencia y probabilidades '
                     'condicionales. Los eventos se definen en la página principal.',
            CONTEO: 'Combinaciones sin reposición y simulación con reposición. La simulación usa la semilla de la '
                    'página principal.'}
        for url, texto in descripciones.items():
            self.assertIn(f'<p class="small text-muted mb-3">{texto}</p>', self._html(url), url)
        titulos = {DESCRIPTIVA: ('Proporción de B', 'Frecuencias acumuladas', 'Tabla agrupada en clases (regla de Sturges)',
                                 'Posición, dispersión, asimetría y atípicos', 'Diferencia entre grupos',
                                 'Tabla de contingencia'),
                   EVENTOS: ('Eventos como conjuntos', 'Contingencia G × B y probabilidad condicional'),
                   CONTEO: ('Conteo sin reposición', 'Simulación con reposición')}
        for url, esperados in titulos.items():
            self.assertEqual(re.findall(r'<h3 class="h5 mb-0 fw-normal">([^<]*)</h3>', self._html(url)),
                             list(esperados), url)
        medidas = self._seccion(self._html(DESCRIPTIVA), 'secMedidasX')
        self.assertEqual(re.findall(r'<p class="small fw-semibold text-muted mb-1">([^<]*)</p>', medidas),
                         ['Posición', 'Dispersión (poblacional, ddof=0)', 'Asimetría', 'Valores atípicos'])
        # the report numbers the sections it shows, in order, after the experiment (Ω)
        informe = self._html(INFORME)
        self.assertEqual(re.findall(r'<span class="numero">([^<]*)</span>', informe),
                         ['Ω'] + [str(i) for i in range(1, 11)])
        self.assertIn('<span class="numero">7</span><h2 class="h5 mb-0">Eventos como conjuntos</h2>', informe)
        self.assertIn('<p class="etiqueta fw-semibold mb-2">Estadística · Análisis de datos</p>', informe)

    def test_informe_sin_tabla_vuelve_al_modulo(self):
        self.assertRedirects(self.client.get(INFORME), PRINCIPAL, fetch_redirect_response=False)

    def test_informe_sin_resultados_lo_avisa(self):
        self._armar_tabla()
        html = self._html(INFORME)
        self.assertIn('Informe de Conteo y Probabilidad', html)
        self.assertIn('Todavía no hay resultados trabajados en 3. Conteo y Probabilidad', html)
        self.assertIn('onclick="window.print()">Descargar PDF</button>', html)
        self.assertIn('@media print', html)
        self.assertNotIn('<img', html)

    def test_informe_recoge_todos_los_resultados_y_graficos(self):
        self._armar_tabla()
        self._evento()
        self._post(pagina='principal', accion='semilla', semilla='2024')
        pedidos = (('descriptiva', 'proporcion', 'tipo', ''), ('descriptiva', 'acumuladas', 'nivel', ', '.join(ORDEN_O)),
                   ('descriptiva', 'sturges', 'monto', ''), ('descriptiva', 'medidas_x', 'monto', ''),
                   ('descriptiva', 'diferencia', 'monto', 'tipo'), ('descriptiva', 'contingencia', 'nivel', 'tipo'),
                   ('eventos', 'conjuntos', '', ''), ('eventos', 'condicional', '', ''),
                   ('conteo', 'conteo', '', ''), ('conteo', 'simulacion', '', ''))
        for pagina, accion, columna, opcion in pedidos:
            self._post(pagina=pagina, accion=accion, columna=columna, opcion=opcion)
        self.assertEqual(len(self._estado()['pedidos']), 10)
        html = self._html(INFORME)
        self.assertNotIn('<img', html)
        for ident in ('infProporcionB', 'infAcumuladas', 'infSturges', 'infMedidasX', 'infDiferenciaGrupos',
                      'infContingencia', 'infConjuntos', 'infCondicional', 'infConteo', 'infSimulacion'):
            self.assertIn(f'id="{ident}"', html)
        self.assertIn('B: «fraude» es «si»', html)
        self.assertIn('Semilla: 2024', html)
        self.assertNotIn('Todavía no hay resultados', html)
        self.assertNotIn('Limpiar', html)
        self.assertNotIn('<form', html)
        # every requested chart goes to the report
        for p in self._estado()['pedidos']:
            if p['accion'] not in ('conjuntos', 'condicional', 'conteo'):
                self._post(pagina='descriptiva', accion='grafico', objetivo=p['accion'], columna=p['columna'],
                           opcion=p['opcion'])
        self.assertEqual(self._html(INFORME).count(IMAGEN), 7)
