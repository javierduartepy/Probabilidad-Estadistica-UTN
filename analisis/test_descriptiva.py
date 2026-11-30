"""2. Descriptiva (Clase 3 guide, points 4.1 to 7) over the work table chosen in 1. Preparación.

The module has a main page (file and work table) and two submenu pages: Frecuencias (4.1, 4.2) and
Medidas (5.1 to 5.4 tendencia central, 6.1 to 6.3 dispersión, 7 coeficiente de variación).
"""
import os
import re
import shutil
import tempfile
from unittest import mock

import numpy as np
import pandas as pd
from django.test import TestCase

from analisis.services import data_loader, graficos
from analisis.tests import df_ejemplo, textos_no_profesionales

PRINCIPAL, FRECUENCIAS, MEDIDAS, GRUPOS = '/modulo-2/', '/modulo-2/frecuencias/', '/modulo-2/medidas/', '/modulo-2/grupos/'
INFORME = '/modulo-2/informe/'
# Page whose forms send each action
PAGINA_DE_ACCION = {'absoluta': 'frecuencias', 'quitar_absoluta': 'frecuencias', 'relativa': 'frecuencias',
                    'grafico_absoluta': 'frecuencias', 'grupos': 'grupos', 'quitar_grupos': 'grupos',
                    'grafico_grupos': 'grupos'}
IMAGEN = '<img class="img-fluid" src="data:image/png;base64,'
SECCIONES_RESULTADO = ('secFrecAbsoluta', 'secFrecRelativa', 'secTendencia', 'secDispersion', 'secCoefVariacion')


class Modulo2DescriptivaTests(TestCase):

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

    def _armar_tabla(self, columnas=('monto', 'tipo', 'fraude', 'sucursal')):
        self.client.post('/modulo-1/tabla/', {'columnas': list(columnas), 'top': '5'})

    def _datos(self, datos):
        datos.setdefault('pagina', PAGINA_DE_ACCION.get(datos.get('accion'), 'medidas'))
        return datos

    def _post(self, **datos):
        return self.client.post('/modulo-2/calcular/', self._datos(datos))

    def _html(self, url=PRINCIPAL):
        return self.client.get(url).content.decode()

    def _seccion(self, html, ident):
        inicio = html.index(f'id="{ident}"')
        return html[inicio:html.index(f'<!-- fin {ident} -->', inicio)]

    def _estado(self):
        return self.client.session.get('descriptiva_modulo2', {}).get('ventas.csv')

    def _monto(self):
        # the guide's values, computed with pandas on the same data read back from the file
        return pd.read_csv(os.path.join(self.ds_dir, 'ventas.csv'))['monto']

    # --- submenu of 2. Descriptiva in the sidebar ---

    def _links_menu(self, html):
        menu = html[html.index('<ul class="nav flex-column">'):]
        menu = menu[:menu.index('</ul>')]
        return re.findall(r'<a class="([^"]*)" href="([^"]*)">([^<]*)</a>', menu)

    def test_menu_lateral_tiene_frecuencias_y_medidas_debajo_de_descriptiva(self):
        self._armar_tabla()
        for url, activo in ((PRINCIPAL, '2. Descriptiva'), (FRECUENCIAS, 'Frecuencias'), (MEDIDAS, 'Medidas'),
                            (GRUPOS, 'Grupo')):
            links = self._links_menu(self._html(url))
            textos = [t for _c, _h, t in links]
            i = textos.index('2. Descriptiva')
            self.assertEqual([(h, t) for _c, h, t in links[i:i + 4]],
                             [(PRINCIPAL, '2. Descriptiva'), (FRECUENCIAS, 'Frecuencias'), (MEDIDAS, 'Medidas'),
                              (GRUPOS, 'Grupo')], url)
            for j in (1, 2, 3):
                self.assertIn('nav-sub', links[i + j][0].split())
            self.assertEqual([t for c, _h, t in links if 'active' in c.split()], [activo], url)

    # --- main page: file and work table linked to 1. Preparación ---

    def test_sin_tabla_de_trabajo_pide_armarla_en_preparacion(self):
        html = self._html()
        self.assertIn('Armá la tabla de trabajo en 1. Preparación', html)
        self.assertIn('href="/modulo-1/"', html)
        self.assertNotIn('id="secFrecAbsoluta"', html)

    def test_muestra_solo_las_columnas_elegidas_y_el_resumen(self):
        self._armar_tabla()
        html = self._html()
        self.assertIn('<h2 class="h4 fw-normal mb-1">2. Descriptiva</h2>', html)
        tabla = html[html.index('id="tablaDescriptiva"'):]
        cabecera = tabla[:tabla.index('</thead>')]
        self.assertEqual(re.findall(r'<th>([^<]*)', cabecera), ['monto', 'tipo', 'fraude', 'sucursal'])
        self.assertEqual(tabla[:tabla.index('</tbody>')].count('<tr>'), 6)  # header + top 5
        self.assertIn('n = 31 registros · 4 atributos activos', html)
        self.assertIn('href="/modulo-1/?editar=1#cardTablaTrabajo"', html)
        self.assertIn('class="btn btn-outline-primary btn-sm" id="btnEditarTabla"', html)
        selector = self._seccion(html, 'cardArchivoDescriptiva')
        self.assertIn('<option value="ventas.csv" selected>ventas.csv</option>', selector)
        self.assertNotIn('id="btnGenerarInforme"', html)  # each module starts with its title

    def test_pagina_principal_no_muestra_resultados(self):
        self._armar_tabla()
        self._post(accion='absoluta', columna='fraude')
        self._post(accion='central', columna='monto', medida='media')
        html = self._html()
        self.assertIn('id="cardArchivoDescriptiva"', html)
        self.assertIn('id="cardTablaDescriptiva"', html)
        for ident in SECCIONES_RESULTADO:
            self.assertNotIn(f'id="{ident}"', html)
        self.assertNotIn('fraude: no 23', html)
        self.assertNotIn('<li>Media: ', html)

    def test_solo_lista_archivos_con_tabla_de_trabajo(self):
        df_ejemplo().to_csv(os.path.join(self.ds_dir, 'otro.csv'), index=False)
        self.client.post('/seleccionar-dataset/', {'dataset_nombre': 'ventas.csv'})
        self._armar_tabla()
        selector = self._seccion(self._html(), 'cardArchivoDescriptiva')
        self.assertIn('value="ventas.csv"', selector)
        self.assertNotIn('value="otro.csv"', selector)

    def test_respeta_filas_ocultas_en_preparacion(self):
        self._armar_tabla()
        self.client.post('/modulo-1/clasificacion/', {'columna': 'sucursal', 'tipo_estadistico': ['Identificador']})
        self.client.post('/modulo-1/repetidas/')
        self.assertIn('n = 5 registros · 4 atributos activos', self._html())
        self.assertIn('n = 5 registros · 4 atributos activos', self._html(MEDIDAS))

    def test_editar_tabla_desde_descriptiva_vuelve_a_descriptiva(self):
        self._armar_tabla()
        r = self.client.post('/modulo-1/tabla/', {'columnas': ['monto', 'nivel'], 'top': '5', 'volver': 'modulo2'})
        self.assertRedirects(r, '/modulo-2/', fetch_redirect_response=False)
        r = self.client.post('/modulo-1/tabla/', {'columnas': ['monto'], 'top': '5'})
        self.assertRedirects(r, '/modulo-1/', fetch_redirect_response=False)
        html = self.client.get('/modulo-1/?editar=1').content.decode()
        self.assertIn("params.get('editar')", html)
        self.assertIn('name="volver"', html)

    def test_editar_tabla_es_global_para_los_submenus(self):
        self._armar_tabla()
        self.client.post('/modulo-1/tabla/', {'columnas': ['monto', 'nivel'], 'top': '5', 'volver': 'modulo2'})
        for url in (PRINCIPAL, FRECUENCIAS, MEDIDAS):
            self.assertIn('n = 31 registros · 2 atributos activos', self._html(url), url)

    # --- submenu pages ---

    def test_subpaginas_empiezan_con_su_titulo(self):
        self._armar_tabla()
        for url, titulo in ((FRECUENCIAS, 'Frecuencias'), (MEDIDAS, 'Medidas')):
            html = self._html(url)
            self.assertIn(f'<h2 class="h4 fw-normal mb-1">{titulo}</h2>', html, url)
            self.assertIn('<p class="small fw-semibold text-dark mb-0">2. Descriptiva · ventas.csv · '
                          'n = 31 registros · 4 atributos activos</p>', html, url)
            self.assertNotIn('id="cardArchivoDescriptiva"', html, url)
            self.assertNotIn('id="tablaDescriptiva"', html, url)
            self.assertIn('id="zonaDescriptiva"', html, url)
        frecuencias, medidas = self._html(FRECUENCIAS), self._html(MEDIDAS)
        self.assertIn('id="secFrecAbsoluta"', frecuencias)
        self.assertIn('id="secFrecRelativa"', frecuencias)
        self.assertNotIn('id="secTendencia"', frecuencias)
        self.assertNotIn('id="secDispersion"', frecuencias)
        for ident in ('secTendencia', 'secDispersion', 'secCoefVariacion'):
            self.assertIn(f'id="{ident}"', medidas)
        self.assertNotIn('id="secFrecAbsoluta"', medidas)
        # the order of the page: tendencia central, dispersión, then coeficiente de variación below
        self.assertLess(medidas.index('id="secTendencia"'), medidas.index('id="secDispersion"'))
        self.assertLess(medidas.index('id="secDispersion"'), medidas.index('id="secCoefVariacion"'))

    def test_subpaginas_sin_tabla_llevan_a_descriptiva(self):
        for url in (FRECUENCIAS, MEDIDAS):
            r = self.client.get(url)
            self.assertEqual(r.status_code, 200, url)
            html = r.content.decode()
            self.assertIn('<a class="btn btn-primary px-4" href="/modulo-2/">Ir a 2. Descriptiva</a>', html, url)
            for ident in SECCIONES_RESULTADO:
                self.assertNotIn(f'id="{ident}"', html, url)

    # --- 4.1 Frecuencia absoluta ---

    def test_frecuencia_absoluta_cuenta_y_controla_la_suma(self):
        self._armar_tabla()
        r = self._post(accion='absoluta', columna='fraude')
        self.assertEqual(r.status_code, 302)
        self.assertEqual(r['Location'], FRECUENCIAS)  # never an anchor: the page must not jump
        sec = self._seccion(self._html(FRECUENCIAS), 'secFrecAbsoluta')
        self.assertIn('fraude: no 23 · si 8', sec)
        self.assertIn('Control de suma: 31', sec)
        self.assertIn('Cantidad total de registros: 31', sec)
        self.assertIn('Nueva frecuencia absoluta', sec)
        self.assertIn('<input type="hidden" name="pagina" value="frecuencias">', sec)

    def test_frecuencias_absolutas_se_acumulan_en_orden(self):
        self._armar_tabla()
        self._post(accion='absoluta', columna='fraude')
        self._post(accion='absoluta', columna='tipo')
        self._post(accion='absoluta', columna='fraude')  # repeated: kept once
        self.assertEqual(self._estado()['absolutas'], ['fraude', 'tipo'])
        sec = self._seccion(self._html(FRECUENCIAS), 'secFrecAbsoluta')
        resumen_tipo = re.search(r'tipo: ([AB]) 15 · ([AB]) 15', sec)  # tie: value_counts() order is free
        self.assertEqual(sorted(resumen_tipo.groups()), ['A', 'B'])
        self.assertLess(sec.index('fraude: no 23'), resumen_tipo.start())
        # 'tipo' has one empty cell: value_counts() leaves it out, so the sum is 30 of 31
        self.assertIn('Control de suma: 30', sec)
        self.assertIn('1 registro vacío no se cuenta', sec)

    def test_frecuencia_absoluta_rechaza_columna_no_apta(self):
        self._armar_tabla()
        self._post(accion='absoluta', columna='nivel')  # not in the work table
        self.assertIsNone(self._estado())
        self.client.post('/modulo-1/clasificacion/', {'columna': 'sucursal', 'tipo_estadistico': ['Identificador']})
        self._post(accion='absoluta', columna='sucursal')
        self.assertIsNone(self._estado())
        html = self._html(FRECUENCIAS)
        self.assertIn('La columna «nivel» no está en la tabla de trabajo.', html)
        self.assertIn('«sucursal» es un Identificador', html)

    # --- 4.2 Frecuencia relativa y porcentaje ---

    def test_frecuencia_relativa_y_porcentaje_reemplazan_el_boton(self):
        self._armar_tabla()
        self._post(accion='absoluta', columna='fraude')
        sec = self._seccion(self._html(FRECUENCIAS), 'secFrecRelativa')
        # each section shows only its own results: no fi repeated from Frecuencia absoluta
        self.assertIn('<p class="fw-semibold mb-2">fraude</p>', sec)
        self.assertNotIn('no 23', sec)
        self.assertNotIn('>fi</th>', sec)
        self.assertEqual(sec.count('>Frecuencia relativa</button>'), 1)
        self.assertEqual(sec.count('>Porcentaje</button>'), 1)

        r = self._post(accion='relativa', columna='fraude', tipo='hi')
        self.assertEqual(r['Location'], FRECUENCIAS)
        sec = self._seccion(self._html(FRECUENCIAS), 'secFrecRelativa')
        self.assertNotIn('>Frecuencia relativa</button>', sec)
        self.assertIn('0.7419', sec)
        self.assertIn('0.2581', sec)
        self.assertIn('Σ hi = 1.0', sec)
        self.assertIn('<tr><td>no</td><td class="text-end">0.7419</td></tr>', sec)
        self.assertNotIn('>fi</th>', sec)
        self.assertEqual(sec.count('>Porcentaje</button>'), 1)

        self._post(accion='relativa', columna='fraude', tipo='porcentaje')
        sec = self._seccion(self._html(FRECUENCIAS), 'secFrecRelativa')
        self.assertNotIn('>Porcentaje</button>', sec)
        self.assertIn('74.19', sec)
        self.assertIn('25.81', sec)
        self.assertIn('Σ % = 100.0', sec)
        self.assertEqual(self._estado()['relativas'], {'fraude': ['hi', 'porcentaje']})

    def test_frecuencia_relativa_exige_una_absoluta_previa(self):
        self._armar_tabla()
        self._post(accion='relativa', columna='fraude', tipo='hi')
        self.assertIsNone(self._estado())
        self.assertIn('Primero calculá la frecuencia absoluta de «fraude».', self._html(FRECUENCIAS))

    # --- 5.1 to 5.3 Medidas de tendencia central ---

    def test_media_mediana_y_moda_se_conservan_por_columna(self):
        self._armar_tabla()
        for medida in ('media', 'mediana', 'moda'):
            r = self._post(accion='central', columna='monto', medida=medida)
            self.assertEqual(r['Location'], MEDIDAS)
        sec = self._seccion(self._html(MEDIDAS), 'secTendencia')
        self.assertIn('Media: 27.55', sec)
        self.assertIn('Mediana: 25.50', sec)
        self.assertIn('Moda: 15.50', sec)
        self.assertIn('<input type="hidden" name="pagina" value="medidas">', sec)
        self.assertEqual(self._estado()['centrales'],
                         [['monto', 'media'], ['monto', 'mediana'], ['monto', 'moda']])

    def test_moda_admite_varias_y_columnas_de_texto(self):
        self._armar_tabla()
        self._post(accion='central', columna='tipo', medida='moda')
        self._post(accion='central', columna='fraude', medida='moda')
        sec = self._seccion(self._html(MEDIDAS), 'secTendencia')
        self.assertIn('Modas: A · B', sec)  # mode() returns the modes sorted
        self.assertIn('Moda: no', sec)

    def test_media_y_mediana_rechazan_columnas_de_texto(self):
        self._armar_tabla()
        self._post(accion='central', columna='tipo', medida='media')
        self._post(accion='central', columna='fraude', medida='mediana')
        self.assertIsNone(self._estado())
        html = self._html(MEDIDAS)
        self.assertIn('No se puede calcular la media de «tipo»: es una columna de texto (categórica).', html)
        self.assertIn('No se puede calcular la mediana de «fraude»: es una columna de texto (categórica).', html)

    def test_media_ignora_los_guiones_de_completar_con_sn(self):
        df = df_ejemplo()
        df.loc[3, 'monto'] = np.nan
        df.to_csv(os.path.join(self.ds_dir, 'ventas.csv'), index=False)
        self._armar_tabla()
        self.client.post('/modulo-1/completar-sn/')
        self._post(accion='central', columna='monto', medida='media')
        esperado = df['monto'].mean()
        self.assertIn(f'Media: {esperado:,.2f}', self._seccion(self._html(MEDIDAS), 'secTendencia'))

    def test_accion_desconocida_no_guarda_nada(self):
        self._armar_tabla()
        self._post(accion='varianza', columna='monto')
        self._post(accion='central', columna='monto', medida='varianza')
        self.assertIsNone(self._estado())

    # --- in place: no reload, no scroll (fetch gets the page's result sections back) ---

    def _fetch(self, **datos):
        return self.client.post('/modulo-2/calcular/', self._datos(datos), HTTP_X_REQUESTED_WITH='fetch')

    def test_accion_en_el_lugar_devuelve_solo_las_secciones(self):
        self._armar_tabla()
        r = self._fetch(accion='absoluta', columna='fraude')
        self.assertEqual(r.status_code, 200)
        html = r.content.decode()
        self.assertIn('fraude: no 23 · si 8', self._seccion(html, 'secFrecAbsoluta'))
        self.assertNotIn('<html', html)
        self.assertNotIn('id="tablaDescriptiva"', html)
        self.assertNotIn('id="secTendencia"', html)  # only the Frecuencias page
        self.assertEqual(self._estado()['absolutas'], ['fraude'])
        # the column just used stays selected in its picker
        self.assertIn('<option value="fraude" selected>', html)

    def test_accion_en_el_lugar_de_medidas_devuelve_solo_medidas(self):
        self._armar_tabla()
        r = self._fetch(accion='dispersion', columna='monto')
        self.assertEqual(r.status_code, 200)
        html = r.content.decode()
        self.assertIn('Rango: 87.50', self._seccion(html, 'secDispersion'))
        for ident in ('secTendencia', 'secCoefVariacion'):
            self.assertIn(f'id="{ident}"', html)
        self.assertNotIn('id="secFrecAbsoluta"', html)
        self.assertNotIn('id="secFrecRelativa"', html)
        self.assertNotIn('<html', html)
        self.assertNotIn('<h2', html)
        self.assertIn('<option value="monto" selected>', self._seccion(html, 'secDispersion'))

    def test_error_en_el_lugar_aparece_en_su_seccion(self):
        self._armar_tabla()
        html = self._fetch(accion='central', columna='tipo', medida='media').content.decode()
        self.assertIn('No se puede calcular la media de «tipo»', self._seccion(html, 'secTendencia'))
        self.assertIsNone(self._estado())
        # an in-place error is not repeated as a message on the next full page
        self.assertNotIn('No se puede calcular', self._html(MEDIDAS))

    def test_la_pagina_no_salta_ni_se_desplaza(self):
        self._armar_tabla()
        self._post(accion='absoluta', columna='fraude')
        for url in (FRECUENCIAS, MEDIDAS):
            html = self._html(url)
            self.assertIn("headers: {'X-Requested-With': 'fetch'}", html, url)
            self.assertIn('window.scrollTo(0, y)', html, url)
            self.assertNotIn('scrollIntoView', html, url)
            self.assertNotIn('href="?nueva=1', html, url)
            self.assertNotIn('href="#', html, url)
        self.assertIn('<button class="btn btn-primary px-4" type="button" id="btnNuevaAbsoluta">Nueva frecuencia absoluta</button>',
                      self._html(FRECUENCIAS))

    def test_redirecciones_vuelven_a_su_pagina_sin_anclas(self):
        self._armar_tabla()
        for datos, url in (({'accion': 'absoluta', 'columna': 'fraude'}, FRECUENCIAS),
                           ({'accion': 'quitar_absoluta', 'columna': 'fraude'}, FRECUENCIAS),
                           ({'accion': 'central', 'columna': 'monto', 'medida': 'media'}, MEDIDAS),
                           ({'accion': 'dispersion', 'columna': 'tipo'}, MEDIDAS),  # error: same page
                           ({'accion': 'cv', 'columna': 'monto'}, MEDIDAS),
                           ({'accion': 'quitar_cv', 'columna': 'monto'}, MEDIDAS)):
            r = self._post(**datos)
            self.assertEqual(r.status_code, 302, datos)
            self.assertEqual(r['Location'], url, datos)
            self.assertNotIn('#', r['Location'])

    # --- Eliminar frecuencia absoluta ---

    def test_eliminar_frecuencia_absoluta_quita_tambien_relativa_y_porcentaje(self):
        self._armar_tabla()
        self._post(accion='absoluta', columna='fraude')
        self._post(accion='absoluta', columna='tipo')
        self._post(accion='relativa', columna='fraude', tipo='hi')
        self._post(accion='relativa', columna='fraude', tipo='porcentaje')
        self.assertIn('>Eliminar</button>', self._seccion(self._html(FRECUENCIAS), 'secFrecAbsoluta'))
        html = self._fetch(accion='quitar_absoluta', columna='fraude').content.decode()
        self.assertEqual(self._estado()['absolutas'], ['tipo'])
        self.assertEqual(self._estado()['relativas'], {})
        self.assertNotIn('fraude: no 23', self._seccion(html, 'secFrecAbsoluta'))
        self.assertNotIn('fraude: no 23', self._seccion(html, 'secFrecRelativa'))
        self.assertNotIn('0.7419', html)
        # calculating it again starts without hi or %
        self._post(accion='absoluta', columna='fraude')
        sec = self._seccion(self._html(FRECUENCIAS), 'secFrecRelativa')
        self.assertEqual(sec.count('>Frecuencia relativa</button>'), 2)

    def test_eliminar_una_frecuencia_que_no_existe_no_cambia_nada(self):
        self._armar_tabla()
        self._post(accion='absoluta', columna='fraude')
        html = self._fetch(accion='quitar_absoluta', columna='tipo').content.decode()
        self.assertIn('No hay una frecuencia absoluta de «tipo» para eliminar.', html)
        self.assertEqual(self._estado()['absolutas'], ['fraude'])

    # --- Limpiar una card de medidas de tendencia central ---

    def test_limpiar_card_de_tendencia_quita_media_mediana_y_moda_de_esa_columna(self):
        self._armar_tabla()
        for medida in ('media', 'mediana', 'moda'):
            self._post(accion='central', columna='monto', medida=medida)
        self._post(accion='central', columna='fraude', medida='moda')
        sec = self._seccion(self._html(MEDIDAS), 'secTendencia')
        self.assertEqual(sec.count('>Limpiar</button>'), 2)  # one per card
        html = self._fetch(accion='quitar_central', columna='monto').content.decode()
        self.assertEqual(self._estado()['centrales'], [['fraude', 'moda']])
        sec = self._seccion(html, 'secTendencia')
        self.assertNotIn('<li>Media: ', sec)
        self.assertNotIn('<li>Mediana: ', sec)
        self.assertNotIn('Moda: 15.50', sec)
        self.assertIn('Moda: no', sec)

    def test_limpiar_card_inexistente_no_cambia_nada(self):
        self._armar_tabla()
        self._post(accion='central', columna='fraude', medida='moda')
        html = self._fetch(accion='quitar_central', columna='monto').content.decode()
        self.assertIn('No hay medidas de «monto» para limpiar.', self._seccion(html, 'secTendencia'))
        self.assertEqual(self._estado()['centrales'], [['fraude', 'moda']])

    # --- 5.4 Diferencia media - mediana (in the same card) ---

    def test_boton_diferencia_aparece_solo_con_media_y_mediana(self):
        self._armar_tabla()
        self._post(accion='central', columna='monto', medida='media')
        self.assertNotIn('>Diferencia</button>', self._seccion(self._html(MEDIDAS), 'secTendencia'))
        self._post(accion='central', columna='monto', medida='mediana')
        self.assertEqual(self._seccion(self._html(MEDIDAS), 'secTendencia').count('>Diferencia</button>'), 1)

    def test_diferencia_muestra_resultado_y_lectura_en_la_card(self):
        self._armar_tabla()
        self._post(accion='central', columna='monto', medida='media')
        self._post(accion='central', columna='monto', medida='mediana')
        html = self._fetch(accion='diferencia', columna='monto').content.decode()
        sec = self._seccion(html, 'secTendencia')
        # media 854/31 = 27.548..., mediana 25.5
        self.assertIn('Diferencia media - mediana: 2.05', sec)
        self.assertIn('Lectura preliminar: la media supera a la mediana.', sec)
        self.assertNotIn('>Diferencia</button>', sec)
        self.assertEqual(self._estado()['centrales'][-1], ['monto', 'diferencia'])
        # 'Limpiar' clears the card, the difference included
        self._fetch(accion='quitar_central', columna='monto')
        self.assertEqual(self._estado()['centrales'], [])

    def test_diferencia_lecturas_de_la_guia(self):
        from analisis.services.unidad2_descriptiva import lectura_preliminar
        self.assertEqual(lectura_preliminar(100.0, 99.5), 'Lectura preliminar: media y mediana son muy próximas.')
        self.assertEqual(lectura_preliminar(100.0, 90.0), 'Lectura preliminar: la media supera a la mediana.')
        self.assertEqual(lectura_preliminar(90.0, 100.0), 'Lectura preliminar: la media es menor que la mediana.')

    def test_diferencia_sin_media_y_mediana_no_se_guarda(self):
        self._armar_tabla()
        self._post(accion='central', columna='monto', medida='media')
        html = self._fetch(accion='diferencia', columna='monto').content.decode()
        self.assertIn('Primero calculá la media y la mediana de «monto».', self._seccion(html, 'secTendencia'))
        self.assertEqual(self._estado()['centrales'], [['monto', 'media']])

    # --- 6.1 to 6.3 Medidas de dispersión ---

    def test_dispersion_muestra_rango_varianza_y_desvio_de_la_guia(self):
        self._armar_tabla()
        r = self._post(accion='dispersion', columna='monto')
        self.assertEqual(r['Location'], MEDIDAS)
        monto = self._monto()
        sec = self._seccion(self._html(MEDIDAS), 'secDispersion')
        self.assertIn('<p class="fw-semibold mb-0">monto</p>', sec)
        self.assertIn('<li>Mínimo: 11.50</li>', sec)
        self.assertIn('<li>Máximo: 99.00</li>', sec)
        self.assertIn('<li>Rango: 87.50</li>', sec)
        # population (ddof=0, TFI) and sample (ddof=1) values side by side, each labeled
        lineas = re.findall(r'<li>([^<]*)</li>', sec)
        self.assertEqual(lineas, [
            'Mínimo: 11.50', 'Máximo: 99.00', 'Rango: 87.50',
            f'Varianza poblacional (ddof=0): {monto.var(ddof=0):,.2f}',
            f'Varianza muestral (ddof=1): {monto.var(ddof=1):,.2f}',
            f'Desvío estándar poblacional (ddof=0): {monto.std(ddof=0):,.2f}',
            f'Desvío estándar muestral (ddof=1): {monto.std(ddof=1):,.2f}'])
        self.assertNotEqual(f'{monto.var(ddof=0):,.2f}', f'{monto.var(ddof=1):,.2f}')
        self.assertIn('ddof=0', sec[:sec.index('<div class="border rounded')])  # the help explains both
        self.assertIn('ddof=1', sec[:sec.index('<div class="border rounded')])
        self.assertEqual(self._estado()['dispersion'], ['monto'])
        # each section shows only its own results
        self.assertNotIn('<li>Rango: ', self._seccion(self._html(MEDIDAS), 'secCoefVariacion'))
        self.assertNotIn('<li>Rango: ', self._seccion(self._html(MEDIDAS), 'secTendencia'))

    def test_dispersion_y_cv_solo_ofrecen_columnas_numericas(self):
        self._armar_tabla(('monto', 'items', 'tipo', 'fraude', 'sucursal'))
        html = self._html(MEDIDAS)
        for ident in ('secDispersion', 'secCoefVariacion'):
            sec = self._seccion(html, ident)
            self.assertEqual(re.findall(r'<option value="([^"]*)"', sec), ['monto', 'items'], ident)
            self.assertIn('<button class="btn btn-primary px-4" type="submit">Calcular</button>', sec, ident)

    def test_sin_columnas_numericas_no_hay_selector(self):
        self._armar_tabla(('tipo', 'fraude'))
        html = self._html(MEDIDAS)
        for ident in ('secDispersion', 'secCoefVariacion'):
            sec = self._seccion(html, ident)
            self.assertIn('La tabla de trabajo no tiene columnas numéricas.', sec, ident)
            self.assertNotIn('<select', sec, ident)

    def test_dispersion_y_cv_rechazan_columnas_no_numericas(self):
        self._armar_tabla()
        html = self._fetch(accion='dispersion', columna='tipo').content.decode()
        self.assertIn('No se puede calcular la dispersión de «tipo»: es una columna de texto (categórica).',
                      self._seccion(html, 'secDispersion'))
        html = self._fetch(accion='cv', columna='fraude').content.decode()
        self.assertIn('No se puede calcular el coeficiente de variación de «fraude»: es una columna de texto '
                      '(categórica).', self._seccion(html, 'secCoefVariacion'))
        html = self._fetch(accion='dispersion', columna='nivel').content.decode()
        self.assertIn('La columna «nivel» no está en la tabla de trabajo.', self._seccion(html, 'secDispersion'))
        self.assertIsNone(self._estado())

    def test_dispersion_rechaza_columna_clasificada_como_cualitativa(self):
        self._armar_tabla()
        # monto has decimals: Cualitativa ordinal is the qualitative type 1. Preparación allows
        self.client.post('/modulo-1/clasificacion/', {'columna': 'monto', 'tipo_estadistico': ['Cualitativa ordinal']})
        html = self._fetch(accion='dispersion', columna='monto').content.decode()
        self.assertIn('No se puede calcular la dispersión de «monto»: está clasificada como Cualitativa ordinal '
                      'en 1. Preparación.', self._seccion(html, 'secDispersion'))
        self.assertIsNone(self._estado())

    def test_limpiar_card_de_dispersion(self):
        self._armar_tabla(('monto', 'items'))
        self._post(accion='dispersion', columna='monto')
        self._post(accion='dispersion', columna='items')
        self._post(accion='dispersion', columna='monto')  # repeated: kept once
        self.assertEqual(self._estado()['dispersion'], ['monto', 'items'])
        sec = self._seccion(self._html(MEDIDAS), 'secDispersion')
        self.assertEqual(sec.count('<button class="btn btn-cancelar btn-sm" type="submit">Limpiar</button>'), 2)
        html = self._fetch(accion='quitar_dispersion', columna='monto').content.decode()
        self.assertEqual(self._estado()['dispersion'], ['items'])
        sec = self._seccion(html, 'secDispersion')
        self.assertNotIn('Rango: 87.50', sec)
        self.assertIn('<p class="fw-semibold mb-0">items</p>', sec)
        html = self._fetch(accion='quitar_dispersion', columna='monto').content.decode()
        self.assertIn('No hay resultados de «monto» para limpiar.', self._seccion(html, 'secDispersion'))
        self.assertEqual(self._estado()['dispersion'], ['items'])

    # --- 7 Coeficiente de variación ---

    def test_coeficiente_de_variacion_de_la_guia(self):
        self._armar_tabla()
        r = self._post(accion='cv', columna='monto')
        self.assertEqual(r['Location'], MEDIDAS)
        monto = self._monto()
        cv_pob = (monto.std(ddof=0) / monto.mean()) * 100
        cv_mue = (monto.std(ddof=1) / monto.mean()) * 100
        sec = self._seccion(self._html(MEDIDAS), 'secCoefVariacion')
        self.assertEqual(re.findall(r'<li>([^<]*)</li>', sec),
                         [f'Coeficiente de variación poblacional (ddof=0): {cv_pob:.2f}%',
                          f'Coeficiente de variación muestral (ddof=1): {cv_mue:.2f}%'])
        self.assertNotEqual(f'{cv_pob:.2f}', f'{cv_mue:.2f}')
        self.assertIn('ddof=0', sec[:sec.index('<div class="border rounded')])
        self.assertIn('ddof=1', sec[:sec.index('<div class="border rounded')])
        self.assertNotIn('<li>Rango: ', sec)
        self.assertEqual(self._estado()['cv'], ['monto'])

    def test_limpiar_card_de_coeficiente_de_variacion(self):
        self._armar_tabla(('monto', 'items'))
        self._post(accion='cv', columna='monto')
        self._post(accion='cv', columna='items')
        self._post(accion='dispersion', columna='monto')
        sec = self._seccion(self._html(MEDIDAS), 'secCoefVariacion')
        self.assertEqual(sec.count('>Limpiar</button>'), 2)
        html = self._fetch(accion='quitar_cv', columna='monto').content.decode()
        self.assertEqual(self._estado()['cv'], ['items'])
        self.assertEqual(self._estado()['dispersion'], ['monto'])  # the other section is untouched
        self.assertNotIn('<p class="fw-semibold mb-0">monto</p>', self._seccion(html, 'secCoefVariacion'))
        self.assertIn('Rango: 87.50', self._seccion(html, 'secDispersion'))

    def test_coeficiente_de_variacion_con_media_cero_no_se_guarda(self):
        df = df_ejemplo()
        df['saldo'] = [i - 15 for i in range(len(df))]  # 31 rows: mean exactly 0
        df.to_csv(os.path.join(self.ds_dir, 'ventas.csv'), index=False)
        self._armar_tabla(('monto', 'saldo'))
        html = self._fetch(accion='cv', columna='saldo').content.decode()
        self.assertIn('No se puede calcular el coeficiente de variación de «saldo»: la media es 0.',
                      self._seccion(html, 'secCoefVariacion'))
        self.assertIsNone(self._estado())

    # --- saved state ---

    def test_sesion_anterior_sin_dispersion_sigue_funcionando(self):
        self._armar_tabla()
        sesion = self.client.session
        sesion['descriptiva_modulo2'] = {'ventas.csv': {'absolutas': [], 'relativas': {},
                                                        'centrales': [['monto', 'media']]}}
        sesion.save()
        self.assertIn('Media: 27.55', self._seccion(self._html(MEDIDAS), 'secTendencia'))
        self._post(accion='dispersion', columna='monto')
        self._post(accion='cv', columna='monto')
        estado = self._estado()
        self.assertEqual((estado['centrales'], estado['dispersion'], estado['cv']),
                         ([['monto', 'media']], ['monto'], ['monto']))

    def test_columna_que_sale_de_la_tabla_no_se_muestra(self):
        self._armar_tabla(('monto', 'items'))
        self._post(accion='dispersion', columna='items')
        self._post(accion='cv', columna='items')
        self._armar_tabla(('monto',))
        html = self._html(MEDIDAS)
        self.assertNotIn('<p class="fw-semibold mb-0">items</p>', html)

    def test_dispersion_y_cv_piden_al_menos_dos_valores(self):
        df = df_ejemplo().head(1)
        df.to_csv(os.path.join(self.ds_dir, 'ventas.csv'), index=False)
        self._armar_tabla()
        for accion in ('dispersion', 'cv'):
            html = self._fetch(accion=accion, columna='monto').content.decode()
            self.assertIn('Se necesitan al menos 2 valores numéricos en «monto»', html)
            self.assertNotIn('nan', html)
        estado = self._estado() or {}
        self.assertFalse(estado.get('dispersion'))
        self.assertFalse(estado.get('cv'))

    def test_columna_numerica_clasificada_cualitativa_no_se_ofrece(self):
        self._armar_tabla()
        self.client.post('/modulo-1/clasificacion/', {'columna': 'monto', 'tipo_estadistico': ['Cualitativa ordinal']})
        html = self.client.get('/modulo-2/medidas/').content.decode()
        for ident in ('secDispersion', 'secCoefVariacion'):
            self.assertNotIn('<option value="monto"', self._seccion(html, ident))

    # --- submenu Grupo: Comparar grupos (notebook points 10, 10.1 and 11) ---

    def _resumen(self, grupo, numerica='monto'):
        # the notebook's calculation, with pandas on the same data read back from the file
        df = pd.read_csv(os.path.join(self.ds_dir, 'ventas.csv'))
        r = df.groupby(grupo)[numerica].agg(['count', 'mean', 'median', 'std'])
        r['std_pob'] = df.groupby(grupo)[numerica].std(ddof=0)
        r['cv_%'] = (r['std'] / r['mean']) * 100
        r['cv_pob'] = (r['std_pob'] / r['mean']) * 100
        return r.sort_values('mean', ascending=False)

    GRUPOS_CABECERA = ['Grupo', 'Casos (count)', 'Media (mean)', 'Mediana (median)', 'Desvío poblacional (ddof=0)',
                       'Desvío muestral (ddof=1)', 'CV % poblacional', 'CV % muestral']

    def _filas_esperadas(self, grupo):
        return [[str(g), str(int(f['count'])), f"{f['mean']:,.2f}", f"{f['median']:,.2f}", f"{f['std_pob']:,.2f}",
                 f"{f['std']:,.2f}", f"{f['cv_pob']:.2f}%", f"{f['cv_%']:.2f}%"]
                for g, f in self._resumen(grupo).iterrows()]

    def _filas(self, seccion):
        cuerpo = seccion[seccion.index('<tbody>'):seccion.index('</tbody>')]
        return [re.findall(r'<td[^>]*>([^<]*)</td>', f) for f in re.findall(r'<tr>(.*?)</tr>', cuerpo)]

    def _opciones(self, seccion, nombre):
        select = seccion[seccion.index(f'name="{nombre}"'):]
        return re.findall(r'<option value="([^"]*)"', select[:select.index('</select>')])

    def test_selectores_separan_columnas_de_agrupacion_y_numericas(self):
        self._armar_tabla()
        sec = self._seccion(self._html(GRUPOS), 'secGrupos')
        self.assertEqual(self._opciones(sec, 'columna'), ['tipo', 'fraude', 'sucursal'])
        self.assertEqual(self._opciones(sec, 'numerica'), ['monto'])
        self.assertIn('<button class="btn btn-primary px-4" type="submit">Comparar</button>', sec)
        # only the active columns of the work table: hidden columns (items, nivel) never appear
        self.assertNotIn('value="items"', sec)
        self.assertNotIn('value="nivel"', sec)

    def test_comparar_muestra_tabla_ordenada_por_media_e_indicadores(self):
        self._armar_tabla()
        r = self._post(accion='grupos', columna='tipo', numerica='monto')
        self.assertRedirects(r, GRUPOS, fetch_redirect_response=False)
        self.assertEqual(self._estado()['grupos'], [['tipo', 'monto']])
        sec = self._seccion(self._html(GRUPOS), 'secGrupos')
        self.assertIn('<p class="fw-semibold mb-0">tipo × monto</p>', sec)
        cabecera = sec[sec.index('<thead'):sec.index('</thead>')]
        self.assertEqual(re.findall(r'<th(?: [^>]*)?>([^<]*)', cabecera), self.GRUPOS_CABECERA)
        esperado = self._resumen('tipo')
        self.assertEqual(self._filas(sec), self._filas_esperadas('tipo'))
        mayor_media = esperado['mean'].idxmax()
        mayor_cv = esperado['cv_pob'].idxmax()  # TFI: relative heterogeneity with the population CV
        self.assertIn(f"Grupo con mayor media: {mayor_media} ({esperado.loc[mayor_media, 'mean']:,.2f})", sec)
        self.assertIn(f"Grupo con mayor heterogeneidad relativa: {mayor_cv} "
                      f"({esperado.loc[mayor_cv, 'cv_pob']:.2f}%)", sec)
        ayuda = sec[:sec.index('<div class="border rounded')]
        self.assertIn('ddof=0', ayuda)
        self.assertIn('ddof=1', ayuda)

    def test_comparaciones_se_acumulan_y_limpiar_quita_solo_una(self):
        self._armar_tabla()
        self._post(accion='grupos', columna='tipo', numerica='monto')
        self._post(accion='grupos', columna='fraude', numerica='monto')
        self._post(accion='grupos', columna='tipo', numerica='monto')  # repeated: not duplicated
        self.assertEqual(self._estado()['grupos'], [['tipo', 'monto'], ['fraude', 'monto']])
        sec = self._seccion(self._html(GRUPOS), 'secGrupos')
        self.assertIn('tipo × monto', sec)
        self.assertIn('fraude × monto', sec)
        self.assertEqual(sec.count('>Limpiar</button>'), 2)
        self._post(accion='quitar_grupos', columna='tipo', numerica='monto')
        self.assertEqual(self._estado()['grupos'], [['fraude', 'monto']])
        sec = self._seccion(self._html(GRUPOS), 'secGrupos')
        self.assertNotIn('tipo × monto', sec)
        self.assertIn('fraude × monto', sec)

    def test_validaciones_no_cambian_lo_guardado(self):
        self._armar_tabla()
        self._post(accion='grupos', columna='fraude', numerica='monto')
        casos = (
            ({'columna': 'monto', 'numerica': 'monto'}, 'Elegí columnas distintas para agrupar y para resumir.'),
            ({'columna': 'monto', 'numerica': 'tipo'}, '«monto» no es una columna categórica para agrupar.'),
            ({'columna': 'tipo', 'numerica': 'fraude'},
             'No se puede calcular la comparación de grupos de «fraude»: es una columna de texto (categórica).'),
            ({'columna': 'items', 'numerica': 'monto'}, 'La columna «items» no está en la tabla de trabajo.'),
        )
        for datos, mensaje in casos:
            html = self._fetch(accion='grupos', **datos).content.decode()
            self.assertIn(mensaje, self._seccion(html, 'secGrupos'), datos)
            self.assertEqual(self._estado()['grupos'], [['fraude', 'monto']], datos)
        html = self._fetch(accion='quitar_grupos', columna='tipo', numerica='monto').content.decode()
        self.assertIn('No hay una comparación «tipo × monto» para limpiar.', html)

    def test_columna_clasificada_cualitativa_agrupa_y_no_se_resume(self):
        self._armar_tabla(('monto', 'items', 'tipo'))
        self.client.post('/modulo-1/clasificacion/', {'columna': 'monto', 'tipo_estadistico': ['Cualitativa ordinal']})
        sec = self._seccion(self._html(GRUPOS), 'secGrupos')
        self.assertEqual(self._opciones(sec, 'columna'), ['monto', 'tipo'])
        self.assertEqual(self._opciones(sec, 'numerica'), ['items'])

    def test_avisos_sin_columnas_aptas(self):
        self._armar_tabla(('monto',))
        sec = self._seccion(self._html(GRUPOS), 'secGrupos')
        self.assertIn('La tabla de trabajo no tiene columnas categóricas para agrupar.', sec)
        self.assertNotIn('>Comparar</button>', sec)
        self._armar_tabla(('tipo', 'fraude'))
        sec = self._seccion(self._html(GRUPOS), 'secGrupos')
        self.assertIn('La tabla de trabajo no tiene columnas numéricas para resumir.', sec)
        self.assertNotIn('>Comparar</button>', sec)

    def test_accion_en_el_lugar_devuelve_solo_grupos(self):
        self._armar_tabla()
        html = self._fetch(accion='grupos', columna='fraude', numerica='monto').content.decode()
        self.assertIn('fraude × monto', self._seccion(html, 'secGrupos'))
        self.assertNotIn('id="secTendencia"', html)
        self.assertNotIn('<html', html)
        self.assertIn('<option value="fraude" selected>', html)
        self.assertIn('<option value="monto" selected>', html)


    # --- Exportar Informe: every result worked in 2. Descriptiva in one printable page ---

    def test_boton_exportar_informe_en_la_pagina_principal(self):
        self.assertNotIn('id="btnExportarInforme"', self._html())  # no work table yet
        self._armar_tabla()
        self.assertIn('<a class="btn btn-primary px-4" id="btnExportarInforme" href="/modulo-2/informe/" '
                      'target="_blank" rel="noopener">Exportar Informe</a>', self._html())

    def test_informe_sin_tabla_vuelve_a_descriptiva(self):
        self.client.post('/seleccionar-dataset/', {'dataset_nombre': 'ventas.csv'})
        self.assertRedirects(self.client.get(INFORME), PRINCIPAL, fetch_redirect_response=False)

    def test_informe_sin_resultados_lo_avisa(self):
        self._armar_tabla()
        html = self._html(INFORME)
        self.assertIn('Informe de Estadística Descriptiva', html)
        self.assertIn('ventas.csv', html)
        self.assertIn('n = 31 registros · 4 atributos activos', html)
        self.assertIn('Todavía no hay resultados trabajados en 2. Descriptiva.', html)
        for ident in ('infFrecuencias', 'infTendencia', 'infDispersion', 'infCV', 'infGrupos'):
            self.assertNotIn(f'id="{ident}"', html)

    def test_informe_recoge_todos_los_resultados_trabajados(self):
        self._armar_tabla()
        self._post(accion='absoluta', columna='fraude')
        self._post(accion='relativa', columna='fraude', tipo='porcentaje')
        for medida in ('media', 'mediana'):
            self._post(accion='central', columna='monto', medida=medida)
        self._post(accion='diferencia', columna='monto')
        self._post(accion='dispersion', columna='monto')
        self._post(accion='cv', columna='monto')
        self._post(accion='grupos', columna='tipo', numerica='monto')
        html = self._html(INFORME)
        self.assertNotIn('Todavía no hay resultados', html)
        frec = self._seccion(html, 'infFrecuencias')
        self.assertIn('Control de suma: 31', frec)
        self.assertIn('Σ % = 100.0', frec)
        self.assertNotIn('Σ hi', frec)  # only the relative frequencies that were calculated
        tendencia = self._seccion(html, 'infTendencia')
        self.assertIn(f'Media: {self._monto().mean():,.2f}', tendencia)
        self.assertIn(f'Mediana: {self._monto().median():,.2f}', tendencia)
        self.assertIn('Lectura preliminar', tendencia)
        monto = self._monto()
        dispersion = self._seccion(html, 'infDispersion')
        self.assertIn('Rango: 87.50', dispersion)
        self.assertIn(f'<li>Varianza poblacional (ddof=0): {monto.var(ddof=0):,.2f}</li>', dispersion)
        self.assertIn(f'<li>Varianza muestral (ddof=1): {monto.var(ddof=1):,.2f}</li>', dispersion)
        self.assertIn(f'<li>Desvío estándar poblacional (ddof=0): {monto.std(ddof=0):,.2f}</li>', dispersion)
        self.assertIn(f'<li>Desvío estándar muestral (ddof=1): {monto.std(ddof=1):,.2f}</li>', dispersion)
        cv = self._seccion(html, 'infCV')
        self.assertIn(f'<li>Coeficiente de variación poblacional (ddof=0): '
                      f'{monto.std(ddof=0) / monto.mean() * 100:.2f}%</li>', cv)
        self.assertIn(f'<li>Coeficiente de variación muestral (ddof=1): '
                      f'{monto.std(ddof=1) / monto.mean() * 100:.2f}%</li>', cv)
        grupos = self._seccion(html, 'infGrupos')
        self.assertIn('tipo × monto', grupos)
        cabecera = grupos[grupos.index('<thead'):grupos.index('</thead>')]
        self.assertEqual(re.findall(r'<th(?: [^>]*)?>([^<]*)', cabecera), self.GRUPOS_CABECERA)
        self.assertEqual(self._filas(grupos), self._filas_esperadas('tipo'))
        # charts only when requested with their button
        self.assertNotIn('<img', html)
        self.assertIn('Grupo con mayor media:', grupos)
        self.assertIn('Grupo con mayor heterogeneidad relativa:', grupos)
        # the PDF comes from the browser's print dialog; the toolbar is not printed
        self.assertIn('id="btnDescargarPdf"', html)
        self.assertIn('window.print()', html)
        self.assertIn('@media print', html)

    def test_textos_profesionales_sin_numeracion_ni_referencias_academicas(self):
        self._armar_tabla()
        self._post(accion='absoluta', columna='fraude')
        self._post(accion='relativa', columna='fraude', tipo='hi')
        for medida in ('media', 'mediana', 'moda'):
            self._post(accion='central', columna='monto', medida=medida)
        self._post(accion='diferencia', columna='monto')
        self._post(accion='cv', columna='monto')
        self._post(accion='grupos', columna='tipo', numerica='monto')
        for url in (PRINCIPAL, FRECUENCIAS, MEDIDAS, GRUPOS, INFORME):
            self.assertEqual(textos_no_profesionales(self._html(url)), [], url)
        monto = self._monto()
        tendencia = self._seccion(self._html(MEDIDAS), 'secTendencia')
        self.assertIn(f'<li>Media: {monto.mean():,.2f}</li>', tendencia)
        self.assertIn(f'<li>Mediana: {monto.median():,.2f}</li>', tendencia)
        dispersion = self._seccion(self._html(MEDIDAS), 'secDispersion')
        self.assertIn('Rango: máximo − mínimo · Varianza: .var() · Desvío estándar: .std(), en la misma unidad que '
                      'los datos. Cada una en dos versiones: poblacional (ddof=0, divide por n) y muestral (ddof=1, '
                      'divide por n − 1). Solo columnas numéricas.', dispersion)
        self.assertIn('CV = (desvío estándar / media) × 100: dispersión relativa al promedio, en %.',
                      self._seccion(self._html(MEDIDAS), 'secCoefVariacion'))
        # the report numbers the sections it shows, in order: no Medidas de dispersión was requested
        html = self._html(INFORME)
        self.assertEqual(re.findall(r'<span class="numero">([^<]*)</span>', html), ['1', '2', '3', '4'])
        for numero, titulo in (('1', 'Frecuencias'), ('2', 'Medidas de tendencia central'),
                               ('3', 'Coeficiente de variación'), ('4', 'Comparar grupos')):
            self.assertIn(f'<span class="numero">{numero}</span><h2 class="h5 mb-0">{titulo}</h2>', html)
        self.assertIn('<p class="etiqueta fw-semibold mb-2">Estadística · Análisis de datos</p>', html)

    # --- Charts on demand (S1): bar chart of a Frecuencia absoluta, comparative box plot of Comparar grupos ---

    BOTON_BARRAS = '<button class="btn btn-primary px-4" type="submit">Gráfico de barras</button>'
    BOTON_CAJA = '<button class="btn btn-primary px-4" type="submit">Diagrama de caja</button>'

    def test_grafico_de_barras_solo_aparece_al_pedirlo_y_va_al_informe(self):
        self._armar_tabla()
        self._post(accion='absoluta', columna='fraude')
        self._post(accion='absoluta', columna='tipo')
        sec = self._seccion(self._html(FRECUENCIAS), 'secFrecAbsoluta')
        self.assertEqual(sec.count(self.BOTON_BARRAS), 2)  # one per card, never drawn automatically
        self.assertNotIn('<img', sec)
        self.assertNotIn('<img', self._html(INFORME))

        html = self._fetch(accion='grafico_absoluta', columna='fraude').content.decode()
        sec = self._seccion(html, 'secFrecAbsoluta')
        self.assertEqual(sec.count(IMAGEN), 1)
        self.assertEqual(sec.count(self.BOTON_BARRAS), 1)  # the chart replaces its button
        # inside the fraude card, before the tipo card
        self.assertLess(sec.index('fraude: no 23'), sec.index(IMAGEN))
        self.assertLess(sec.index(IMAGEN), re.search(r'tipo: [AB] 15', sec).start())
        self.assertIn('alt="Gráfico de barras de fraude"', sec)
        self.assertEqual(self._estado()['graficos_absoluta'], ['fraude'])
        self.assertNotIn('<img', self._seccion(html, 'secFrecRelativa'))
        # repeated request: kept once
        self._post(accion='grafico_absoluta', columna='fraude')
        self.assertEqual(self._estado()['graficos_absoluta'], ['fraude'])
        self.assertEqual(self._seccion(self._html(FRECUENCIAS), 'secFrecAbsoluta').count(IMAGEN), 1)

        frec = self._seccion(self._html(INFORME), 'infFrecuencias')
        self.assertEqual(frec.count(IMAGEN), 1)
        self.assertLess(frec.index('<p class="fw-semibold mb-2">fraude</p>'), frec.index(IMAGEN))
        self.assertLess(frec.index(IMAGEN), frec.index('<p class="fw-semibold mb-2">tipo</p>'))

    def test_grafico_de_barras_dibuja_fi_en_el_orden_de_la_tabla(self):
        self._armar_tabla()
        self._post(accion='absoluta', columna='fraude')
        with mock.patch.object(graficos, 'barras', return_value='data:image/png;base64,AAAA') as barras:
            r = self._post(accion='grafico_absoluta', columna='fraude')
            self.assertEqual(r['Location'], FRECUENCIAS)
            self._html(FRECUENCIAS)
        etiquetas, valores = barras.call_args.args[:2]
        fi = pd.read_csv(os.path.join(self.ds_dir, 'ventas.csv'))['fraude'].value_counts()
        self.assertEqual((list(etiquetas), list(valores)), (list(fi.index), [int(v) for v in fi.values]))
        self.assertEqual((list(etiquetas), list(valores)), (['no', 'si'], [23, 8]))

    def test_eliminar_frecuencia_absoluta_quita_su_grafico(self):
        self._armar_tabla()
        self._post(accion='absoluta', columna='fraude')
        self._post(accion='grafico_absoluta', columna='fraude')
        html = self._fetch(accion='quitar_absoluta', columna='fraude').content.decode()
        self.assertNotIn('<img', html)
        self.assertEqual(self._estado()['graficos_absoluta'], [])
        self.assertNotIn('<img', self._html(INFORME))
        # calculating it again starts with the button, not the chart
        self._post(accion='absoluta', columna='fraude')
        sec = self._seccion(self._html(FRECUENCIAS), 'secFrecAbsoluta')
        self.assertNotIn('<img', sec)
        self.assertEqual(sec.count(self.BOTON_BARRAS), 1)

    def test_grafico_de_barras_sin_frecuencia_absoluta_no_cambia_nada(self):
        self._armar_tabla()
        html = self._fetch(accion='grafico_absoluta', columna='fraude').content.decode()
        self.assertIn('Primero calculá la frecuencia absoluta de «fraude».', self._seccion(html, 'secFrecAbsoluta'))
        self.assertIsNone(self._estado())
        self._post(accion='absoluta', columna='fraude')
        html = self._fetch(accion='grafico_absoluta', columna='tipo').content.decode()
        self.assertIn('Primero calculá la frecuencia absoluta de «tipo».', self._seccion(html, 'secFrecAbsoluta'))
        self.assertNotIn('<img', html)
        self.assertEqual(self._estado()['absolutas'], ['fraude'])
        self.assertEqual(self._estado().get('graficos_absoluta', []), [])

    def test_diagrama_de_caja_solo_aparece_al_pedirlo_y_va_al_informe(self):
        self._armar_tabla()
        self._post(accion='grupos', columna='tipo', numerica='monto')
        self._post(accion='grupos', columna='fraude', numerica='monto')
        sec = self._seccion(self._html(GRUPOS), 'secGrupos')
        self.assertEqual(sec.count(self.BOTON_CAJA), 2)
        self.assertNotIn('<img', sec)
        self.assertNotIn('<img', self._html(INFORME))

        html = self._fetch(accion='grafico_grupos', columna='tipo', numerica='monto').content.decode()
        sec = self._seccion(html, 'secGrupos')
        self.assertEqual(sec.count(IMAGEN), 1)
        self.assertEqual(sec.count(self.BOTON_CAJA), 1)
        self.assertLess(sec.index('tipo × monto'), sec.index(IMAGEN))
        self.assertLess(sec.index(IMAGEN), sec.index('fraude × monto'))
        self.assertIn('alt="Diagrama de caja de monto según tipo"', sec)
        self.assertEqual(self._estado()['graficos_grupos'], [['tipo', 'monto']])
        self._post(accion='grafico_grupos', columna='tipo', numerica='monto')  # repeated: kept once
        self.assertEqual(self._estado()['graficos_grupos'], [['tipo', 'monto']])

        grupos = self._seccion(self._html(INFORME), 'infGrupos')
        self.assertEqual(grupos.count(IMAGEN), 1)
        self.assertLess(grupos.index('tipo × monto'), grupos.index(IMAGEN))
        self.assertLess(grupos.index(IMAGEN), grupos.index('fraude × monto'))

    def test_diagrama_de_caja_usa_los_casos_de_la_tabla_en_su_orden(self):
        self._armar_tabla()
        self._post(accion='grupos', columna='tipo', numerica='monto')
        with mock.patch.object(graficos, 'cajas', return_value='data:image/png;base64,AAAA') as cajas:
            self._post(accion='grafico_grupos', columna='tipo', numerica='monto')
            self._html(GRUPOS)
        series, etiquetas = cajas.call_args.args[:2]
        df = pd.read_csv(os.path.join(self.ds_dir, 'ventas.csv')).dropna(subset=['tipo', 'monto'])
        orden = list(self._resumen('tipo').index)
        self.assertEqual(list(etiquetas), orden)
        self.assertEqual([sorted(float(v) for v in s) for s in series],
                         [sorted(df.loc[df['tipo'] == g, 'monto'].astype(float)) for g in orden])

    def test_limpiar_comparacion_quita_su_diagrama_de_caja(self):
        self._armar_tabla()
        self._post(accion='grupos', columna='tipo', numerica='monto')
        self._post(accion='grafico_grupos', columna='tipo', numerica='monto')
        html = self._fetch(accion='quitar_grupos', columna='tipo', numerica='monto').content.decode()
        self.assertNotIn('<img', html)
        self.assertEqual(self._estado()['graficos_grupos'], [])
        self.assertNotIn('<img', self._html(INFORME))
        self._post(accion='grupos', columna='tipo', numerica='monto')
        sec = self._seccion(self._html(GRUPOS), 'secGrupos')
        self.assertNotIn('<img', sec)
        self.assertEqual(sec.count(self.BOTON_CAJA), 1)

    def test_diagrama_de_caja_sin_comparacion_no_cambia_nada(self):
        self._armar_tabla()
        self._post(accion='grupos', columna='fraude', numerica='monto')
        html = self._fetch(accion='grafico_grupos', columna='tipo', numerica='monto').content.decode()
        self.assertIn('No hay una comparación «tipo × monto» para graficar.', self._seccion(html, 'secGrupos'))
        self.assertNotIn('<img', html)
        self.assertEqual(self._estado()['grupos'], [['fraude', 'monto']])
        self.assertEqual(self._estado().get('graficos_grupos', []), [])

    def test_sesion_anterior_sin_graficos_sigue_funcionando(self):
        self._armar_tabla()
        sesion = self.client.session
        sesion['descriptiva_modulo2'] = {'ventas.csv': {'absolutas': ['fraude'], 'relativas': {}, 'centrales': [],
                                                        'grupos': [['tipo', 'monto']]}}
        sesion.save()
        self.assertIn(self.BOTON_BARRAS, self._seccion(self._html(FRECUENCIAS), 'secFrecAbsoluta'))
        self.assertIn(self.BOTON_CAJA, self._seccion(self._html(GRUPOS), 'secGrupos'))
        self.assertNotIn('<img', self._html(INFORME))
        self._post(accion='grafico_absoluta', columna='fraude')
        self._post(accion='grafico_grupos', columna='tipo', numerica='monto')
        estado = self._estado()
        self.assertEqual((estado['graficos_absoluta'], estado['graficos_grupos']), (['fraude'], [['tipo', 'monto']]))
        self.assertEqual(self._html(INFORME).count(IMAGEN), 2)


class CompararGruposCalculoTests(TestCase):
    """Edge cases of cv_% and the point 11 indicators: count < 2 and mean == 0 never divide."""

    def test_grupos_con_un_caso_o_media_cero_no_tienen_cv(self):
        from analisis.services.unidad2_descriptiva import comparar_grupos
        df = pd.DataFrame({'g': ['uno', 'cero', 'cero', 'par', 'par', None], 'x': [5, 0, 0, 1, 3, 100]})
        r = comparar_grupos(df, 'g', 'x')
        self.assertEqual(r['titulo'], 'g × x')
        self.assertEqual([f['grupo'] for f in r['filas']], ['uno', 'par', 'cero'])
        filas = {f['grupo']: f for f in r['filas']}
        # one case: the population std is 0, every other spread value is '—' (count < 2)
        self.assertEqual([filas['uno'][k] for k in ('count', 'std_pob', 'std_mue', 'cv_pob', 'cv_mue')],
                         [1, '0.00', '—', '—', '—'])
        self.assertEqual([filas['cero'][k] for k in ('count', 'std_pob', 'std_mue', 'cv_pob', 'cv_mue')],
                         [2, '0.00', '0.00', '—', '—'])  # mean 0: no CV
        cv_pob = f'{np.std([1, 3], ddof=0) / 2 * 100:.2f}%'
        cv_mue = f'{np.std([1, 3], ddof=1) / 2 * 100:.2f}%'
        self.assertEqual([filas['par'][k] for k in ('std_pob', 'std_mue', 'cv_pob', 'cv_mue')],
                         [f'{np.std([1, 3], ddof=0):,.2f}', f'{np.std([1, 3], ddof=1):,.2f}', cv_pob, cv_mue])
        self.assertEqual(r['mayor_media'], 'Grupo con mayor media: uno (5.00)')
        self.assertEqual(r['mayor_cv'], f'Grupo con mayor heterogeneidad relativa: par ({cv_pob})')

    def test_mayor_heterogeneidad_usa_el_cv_poblacional(self):
        from analisis.services.unidad2_descriptiva import comparar_grupos
        # 'a' has the higher sample CV, 'b' the higher population CV (ddof=0 shrinks small groups more)
        df = pd.DataFrame({'g': ['a', 'a', 'b', 'b', 'b', 'b', 'b', 'b'],
                           'x': [10, 14, 10, 10, 10, 10, 10, 16]})
        cv = {g: (s.std(ddof=0) / s.mean() * 100, s.std(ddof=1) / s.mean() * 100) for g, s in df.groupby('g')['x']}
        self.assertGreater(cv['b'][0], cv['a'][0])
        self.assertGreater(cv['a'][1], cv['b'][1])
        r = comparar_grupos(df, 'g', 'x')
        self.assertEqual(r['mayor_cv'], f"Grupo con mayor heterogeneidad relativa: b ({cv['b'][0]:.2f}%)")

    def test_sin_cv_calculable_lo_informa(self):
        from analisis.services.unidad2_descriptiva import comparar_grupos
        r = comparar_grupos(pd.DataFrame({'g': ['a', 'b', 'b'], 'x': [1, 0, 0]}), 'g', 'x')
        self.assertEqual(r['mayor_cv'], 'Grupo con mayor heterogeneidad relativa: no se puede calcular '
                                        '(ningún grupo tiene al menos 2 casos y media distinta de 0).')
