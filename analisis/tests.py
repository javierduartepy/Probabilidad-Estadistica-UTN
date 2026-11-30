import os
import re
import shutil
import tempfile
from unittest import mock

import numpy as np
import pandas as pd
from django.conf import settings
from django.test import TestCase

import funciones as fn
from analisis.services import data_loader, modulo1_preparacion

ORDEN_O = ['muy bajo', 'bajo', 'medio', 'alto', 'muy alto']


def df_ejemplo():
    """Small synthetic population with every role and a few dirty values."""
    filas = []
    for i in range(30):
        filas.append({
            'monto': 10.5 + i,                      # X
            'items': i % 7,                         # W
            'tipo': 'A' if i % 2 else 'B',          # G
            'nivel': ORDEN_O[i % 5],                # O
            'fraude': 'si' if i % 4 == 0 else 'no',  # B
            'sucursal': f'S{i % 5}',                # U
        })
    df = pd.DataFrame(filas)
    df.loc[0, 'monto'] = 99          # special code in X
    df.loc[1, 'tipo'] = 'NA'         # special text code in G
    df.loc[2, 'items'] = -9          # special code in W
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)  # one exact duplicate
    return df


# Course / school wording that user-facing text must never show (professional analytics tone)
TEXTOS_ACADEMICOS = ('TFI', 'TPI', 'UTN', 'legajo', 'Legajo', 'Clase ', 'guía', 'Guía', 'cuaderno', 'Parte ',
                     'onsigna', 'cátedra', 'alumno', 'trabajo práctico', 'trabajo final')


def _texto(fragmento):
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', '', fragmento)).strip()


def textos_no_profesionales(html):
    """Course wording and guide numbering in a rendered page: school terms anywhere in the HTML; headings
    (h2 to h5) and result block titles numbered like '3.1 Eventos', 'Rango (6.1)' or, below the page title,
    '1. Carga'; result lines whose label (text before ':') carries a guide number like 'Media (5.1)'. Embedded
    data (chart images as data URIs) is not text and is left out."""
    html = re.sub(r'data:[\w/+.-]+;base64,[A-Za-z0-9+/=]+', '', html)
    hallados = [t for t in TEXTOS_ACADEMICOS if t in html]
    titulos = [(m.group(1), _texto(m.group(2))) for m in re.finditer(r'<(h[2-5])\b[^>]*>(.*?)</\1>', html, re.S)]
    titulos += [('p', _texto(t)) for t in re.findall(r'<p class="small fw-semibold text-muted mb-1">(.*?)</p>',
                                                     html, re.S)]
    for etiqueta, t in titulos:
        if (re.match(r'\d+(\.\d+)+\s', t) or re.search(r'\(\d+(\.\d+)*\)', t)
                or (etiqueta != 'h2' and re.match(r'\d+\.\s', t))):
            hallados.append(t)
    for t in (_texto(li) for li in re.findall(r'<li\b[^>]*>(.*?)</li>', html, re.S)):
        if re.match(r'\d+(\.\d+)+\s', t) or re.search(r'\s\(\d+(\.\d+)*\)', t.split(':')[0]):
            hallados.append(t)
    return hallados


def config_ejemplo(**cambios):
    cfg = {
        'roles': {'X': 'monto', 'W': 'items', 'G': 'tipo', 'O': 'nivel', 'B': 'fraude', 'U': 'sucursal'},
        'b_exito': ['si'],
        'o_orden': list(ORDEN_O),
        'codigos_nan': ['99', '-9', 'NA'],
        'duplicados': 'eliminar',
        'w_bins': 3,
        'unidad_analisis': 'Una transacción',
    }
    cfg.update(cambios)
    return cfg


class TextosProfesionalesTests(TestCase):
    def test_imagenes_embebidas_no_son_texto(self):
        imagen = '<img class="img-fluid" src="data:image/png;base64,AbTPIguia+/=" alt="Gráfico">'
        self.assertEqual(textos_no_profesionales(imagen), [])
        self.assertEqual(textos_no_profesionales(imagen + '<p>Informe TPI</p>'), ['TPI'])


class DeteccionCodigosTests(TestCase):
    def test_detecta_codigos_numericos_y_texto(self):
        df = df_ejemplo()
        self.assertEqual(fn.detectar_codigos_especiales(df['monto']), {'99': 1})
        self.assertEqual(fn.detectar_codigos_especiales(df['items']), {'-9': 1})
        self.assertEqual(fn.detectar_codigos_especiales(df['tipo']), {'NA': 1})

    def test_tabla_calidad_una_fila_por_rol(self):
        df = df_ejemplo()
        tabla = fn.tabla_calidad(df, config_ejemplo()['roles'])
        self.assertEqual([f['rol'] for f in tabla], ['X', 'W', 'G', 'O', 'B', 'U'])
        fila_g = tabla[2]
        self.assertEqual(fila_g['variable'], 'tipo')
        self.assertEqual(fila_g['dtype'], 'object')
        self.assertEqual(fila_g['nulos'], 0)
        self.assertEqual(fila_g['distintos'], 3)
        self.assertEqual(fila_g['codigos'], {'NA': 1})


def df_empleados():
    """TechSolutions-like sample (Clase 2 guide) with one problem of each kind."""
    return pd.DataFrame({
        'id_empleado': [1, 2, 3, 3, 5, 5],
        'edad': [30, 250, 22, 40, 45, 45],
        'antiguedad': [5, 2, 15, 10, 3, 3],
        'area': ['Desarrollo', 'desarrollo', 'DESARROLLO', 'Desarrollo ', 'Ventas', 'Ventas'],
        'salario': [100.0, np.nan, 300.0, np.nan, 500.0, 500.0],
    })


class InspeccionGuiaTests(TestCase):
    def test_fuera_de_rango(self):
        filas = fn.fuera_de_rango(df_empleados(), 'edad', 18, 65)
        self.assertEqual(filas['edad'].tolist(), [250])
        self.assertEqual(fn.fuera_de_rango(df_empleados(), 'edad', None, 30)['edad'].tolist(), [250, 40, 45, 45])
        self.assertEqual(fn.fuera_de_rango(df_empleados(), 'edad', 25, None)['edad'].tolist(), [22])

    def test_fuera_de_rango_no_cuenta_vacios(self):
        self.assertEqual(len(fn.fuera_de_rango(df_empleados(), 'salario', 0, 1000)), 0)

    def test_fuera_de_rango_requiere_algun_limite(self):
        with self.assertRaises(ValueError):
            fn.fuera_de_rango(df_empleados(), 'edad', None, None)

    def test_categorias_inconsistentes(self):
        res = fn.categorias_inconsistentes(df_empleados()['area'])
        self.assertEqual(res, [{'normalizada': 'desarrollo',
                                'variantes': ['DESARROLLO', 'Desarrollo', 'Desarrollo ', 'desarrollo'],
                                'n': 4}])
        self.assertEqual(fn.categorias_inconsistentes(pd.Series(['a', 'b', 'a'])), [])

    def test_inconsistencias_entre_variables(self):
        # valid rule: antiguedad <= edad - 18 (guide section 11)
        filas = fn.inconsistencias_entre(df_empleados(), 'antiguedad', '<=', 'edad', -18)
        self.assertEqual(filas[['edad', 'antiguedad']].values.tolist(), [[22, 15]])

    def test_inconsistencias_operador_invalido(self):
        with self.assertRaises(ValueError):
            fn.inconsistencias_entre(df_empleados(), 'antiguedad', '=>', 'edad', 0)

    def test_inspeccion_no_modifica_la_base(self):
        df = df_empleados()
        copia = df.copy()
        fn.fuera_de_rango(df, 'edad', 18, 65)
        fn.categorias_inconsistentes(df['area'])
        fn.inconsistencias_entre(df, 'antiguedad', '<=', 'edad', -18)
        pd.testing.assert_frame_equal(df, copia)


class PrepararTests(TestCase):
    def test_codigos_a_nan_duplicados_y_bitacora(self):
        df_pob, bitacora = fn.preparar(df_ejemplo(), config_ejemplo())
        # 31 rows - 1 duplicate - 3 rows with special codes
        self.assertEqual(len(df_pob), 27)
        self.assertFalse(df_pob.duplicated().any())
        self.assertFalse((df_pob['monto'] == 99).any())
        self.assertEqual(bitacora[0]['filas_antes'], 31)
        self.assertEqual(bitacora[-1]['filas_despues'], 27)
        pasos = [p['paso'] for p in bitacora]
        self.assertIn('Duplicados exactos', pasos)

    def test_conservar_duplicados(self):
        df_pob, _ = fn.preparar(df_ejemplo(), config_ejemplo(duplicados='conservar'))
        self.assertEqual(len(df_pob), 28)

    def test_tipos_O_ordenada_y_B_booleana(self):
        df_pob, _ = fn.preparar(df_ejemplo(), config_ejemplo())
        self.assertTrue(df_pob['nivel'].cat.ordered)
        self.assertEqual(list(df_pob['nivel'].cat.categories), ORDEN_O)
        self.assertEqual(df_pob['B'].dtype, bool)
        self.assertEqual(int(df_pob['B'].sum()), int((df_pob['fraude'] == 'si').sum()))

    def test_variables_derivadas(self):
        df_pob, _ = fn.preparar(df_ejemplo(), config_ejemplo(w_bins=4))
        self.assertEqual(len(df_pob['w_grupo'].cat.categories), 4)
        self.assertFalse(df_pob['w_grupo'].isna().any())
        o3 = df_pob['o_3']
        self.assertTrue(o3.cat.ordered)
        self.assertEqual(len(o3.cat.categories), 3)
        # contiguous blocks of the scale: muy bajo/bajo, medio/alto, muy alto
        mapa = df_pob.groupby('nivel', observed=True)['o_3'].first().astype(str).to_dict()
        self.assertEqual(mapa['muy bajo'], mapa['bajo'])
        self.assertNotEqual(mapa['bajo'], mapa['medio'])

    def test_o3_igual_a_O_si_tiene_tres_categorias(self):
        df = df_ejemplo()
        df['nivel'] = df['nivel'].replace({'muy bajo': 'bajo', 'muy alto': 'alto'})
        df_pob, _ = fn.preparar(df, config_ejemplo(o_orden=['bajo', 'medio', 'alto']))
        self.assertEqual(list(df_pob['o_3'].cat.categories), ['bajo', 'medio', 'alto'])

    def test_valores_fuera_del_orden_de_O_se_eliminan(self):
        df = df_ejemplo()
        df.loc[10, 'nivel'] = 'desconocido'
        df_pob, bitacora = fn.preparar(df, config_ejemplo())
        self.assertNotIn('desconocido', df_pob['nivel'].astype(str).tolist())
        self.assertEqual(len(df_pob), 26)

    def test_assert_falla_si_la_poblacion_queda_vacia(self):
        df = df_ejemplo()
        df['monto'] = 99
        with self.assertRaises(AssertionError):
            fn.preparar(df, config_ejemplo())

    def test_rol_inexistente_es_error_claro(self):
        cfg = config_ejemplo()
        cfg['roles']['X'] = 'no_existe'
        with self.assertRaises(ValueError):
            fn.preparar(df_ejemplo(), cfg)


class VerificacionYClasificacionTests(TestCase):
    def test_verificar_roles(self):
        df_pob, _ = fn.preparar(df_ejemplo(), config_ejemplo())
        reglas = {r['regla']: r for r in fn.verificar_roles(df_pob, config_ejemplo())}
        self.assertTrue(reglas['Proporción de B entre 2 % y 50 %']['ok'])
        self.assertTrue(reglas['G con 2 o 3 categorías']['ok'])
        self.assertTrue(reglas['O con 3 o más categorías']['ok'])
        self.assertTrue(reglas['U agrupa varias filas por unidad']['ok'])

    def test_verificar_roles_detecta_B_fuera_de_rango(self):
        df_pob, _ = fn.preparar(df_ejemplo(), config_ejemplo(b_exito=['si', 'no']))
        reglas = {r['regla']: r for r in fn.verificar_roles(df_pob, config_ejemplo())}
        self.assertFalse(reglas['Proporción de B entre 2 % y 50 %']['ok'])

    def test_clasificacion_compara_tipo_estadistico_y_dtype(self):
        df = df_ejemplo()
        df_pob, _ = fn.preparar(df, config_ejemplo())
        filas = {f['rol']: f for f in fn.clasificar_variables(df, df_pob, config_ejemplo()['roles'])}
        self.assertEqual(filas['X']['tipo_estadistico'], 'Cuantitativa continua')
        self.assertEqual(filas['O']['dtype_original'], 'object')
        self.assertEqual(filas['O']['dtype_final'], 'category')
        self.assertFalse(filas['O']['coincide'])
        self.assertTrue(filas['W']['coincide'])


class Modulo1VistaTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.ds_dir = os.path.join(self.tmp, 'datasets')
        self.datos_dir = os.path.join(self.tmp, 'datos')
        os.makedirs(self.ds_dir)
        df_ejemplo().to_csv(os.path.join(self.ds_dir, 'ventas.csv'), index=False)
        self.patches = [
            mock.patch.object(data_loader, 'DATASETS_DIR', self.ds_dir),
            mock.patch.object(modulo1_preparacion, 'DATOS_DIR', self.datos_dir),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _post_config(self):
        cfg = config_ejemplo()
        datos = {f'rol_{r}': c for r, c in cfg['roles'].items()}
        datos.update({
            'b_exito': 'si',
            'o_orden': '\n'.join(ORDEN_O),
            'codigos_nan': '99, -9, NA',
            'duplicados': 'eliminar',
            'w_bins': '3',
            'unidad_analisis': 'Una transacción',
        })
        return self.client.post('/modulo-1/', datos)

    def test_get_sin_roles_muestra_inspeccion_y_formulario(self):
        r = self.client.get('/modulo-1/')
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, 'Preparación')
        self.assertContains(r, 'Manejo y preparación de datos')
        self.assertContains(r, 'read_csv')
        self.assertContains(r, 'name="rol_X"')
        self.assertNotContains(r, 'Tabla de calidad')

    def test_post_aplica_preparar_y_exporta_csv(self):
        r = self._post_config()
        self.assertEqual(r.status_code, 302)
        r = self.client.get('/modulo-1/')
        self.assertContains(r, 'Tabla de calidad')
        self.assertContains(r, '27')  # final N
        ruta = os.path.join(self.datos_dir, 'ventas_df_pob.csv')
        self.assertTrue(os.path.exists(ruta))
        exportado = pd.read_csv(ruta)
        self.assertEqual(len(exportado), 27)
        self.assertIn('w_grupo', exportado.columns)
        self.assertIn('o_3', exportado.columns)

    def test_descarga_y_proteccion_de_ruta(self):
        self._post_config()
        r = self.client.get('/modulo-1/descargar/ventas_df_pob.csv')
        self.assertEqual(r.status_code, 200)
        self.assertIn('text/csv', r['Content-Type'])
        r = self.client.get('/modulo-1/descargar/..%2F..%2Fmanage.py')
        self.assertEqual(r.status_code, 404)

    def test_config_invalida_muestra_error_sin_exportar(self):
        datos = {f'rol_{r}': 'monto' for r in 'XWGOBU'}
        datos.update({'b_exito': 'x', 'o_orden': 'a\nb\nc', 'codigos_nan': '',
                      'duplicados': 'eliminar', 'w_bins': '3', 'unidad_analisis': ''})
        self.client.post('/modulo-1/', datos)
        r = self.client.get('/modulo-1/')
        self.assertContains(r, 'No se pudo preparar')
        self.assertFalse(os.path.exists(os.path.join(self.datos_dir, 'ventas_df_pob.csv')))

    def test_navegacion_muestra_modulos_en_una_palabra(self):
        r = self.client.get('/modulo-1/')
        for etiqueta in ['1. Preparación', '2. Descriptiva', '3. Conteo y Probabilidad', '4. Probabilidad y Teorema de Bayes',
                         '5. Variables Aleatorias Discretas y Modelos de Probabilidad']:
            self.assertContains(r, etiqueta)
        self.assertNotContains(r, 'U1: Auditoría')
        self.assertNotContains(r, 'class="nav-sub"')

    def test_vista_tiene_titulo_subtitulo_y_tabla_de_consignas(self):
        r = self.client.get('/modulo-1/')
        self.assertContains(r, '1. Preparación</h2>', html=False)
        self.assertContains(r, 'Manejo y preparación de datos')
        for consigna in ['Carga e inspección', 'Calidad de datos', 'Limpieza', 'Función de filtrado',
                         'Variables derivadas', 'Clasificación de variables', 'Guardado']:
            self.assertContains(r, consigna)

    def test_textos_profesionales_sin_numeracion_ni_referencias_academicas(self):
        # module 1 with its work table, the steps of the hidden section filled, and Parametrizar
        self._post_config()
        self._armar_tabla_trabajo()
        self._asignar(X='monto')
        html = self.client.get('/modulo-1/').content.decode()
        self.assertIn('<h3 class="h5 mb-0">Pasos de preparación</h3>', html)
        self.assertIn('<h3 class="h5">Carga e inspección</h3>', html)
        self.assertIn('<h3 class="h5">Guardado</h3>', html)
        for url, pagina in (('/modulo-1/', html), ('/parametrizar/', self._get_parametrizar())):
            self.assertEqual(textos_no_profesionales(pagina), [], url)
        self.assertIn('Estadística <br><span class="text-secondary fw-normal" style="font-size: 0.75rem;">'
                      'Análisis de datos</span>', html)
        self.assertIn('<th>Uso</th>', self._get_parametrizar())

    def test_carga_de_varios_archivos_desde_el_modulo(self):
        from django.core.files.uploadedfile import SimpleUploadedFile
        a = SimpleUploadedFile('a.csv', b'x,y\n1,2\n3,4\n', content_type='text/csv')
        b = SimpleUploadedFile('b.json', b'[{"x": 1, "y": 2}, {"x": 3, "y": 4}]', content_type='application/json')
        r = self.client.post('/subir-dataset/', {'archivo_csv': [a, b]}, HTTP_REFERER='/modulo-1/')
        self.assertEqual(r.status_code, 302)
        self.assertTrue(os.path.exists(os.path.join(self.ds_dir, 'a.csv')))
        self.assertTrue(os.path.exists(os.path.join(self.ds_dir, 'b.json')))
        self.assertIn('b.json', data_loader.listar_datasets())
        r = self.client.get('/modulo-1/')
        self.assertContains(r, 'pd.read_json')  # last uploaded file becomes active

    def test_carga_desde_el_modulo_no_activa_el_archivo(self):
        from django.core.files.uploadedfile import SimpleUploadedFile
        self.client.post('/seleccionar-dataset/', {'dataset_nombre': 'ventas.csv'})
        a = SimpleUploadedFile('a.csv', b'x,y\n1,2\n', content_type='text/csv')
        r = self.client.post('/subir-dataset/', {'archivo_csv': [a], 'activar': '0'}, HTTP_REFERER='/modulo-1/')
        self.assertEqual(r.status_code, 302)
        self.assertTrue(os.path.exists(os.path.join(self.ds_dir, 'a.csv')))
        self.assertEqual(self.client.session['dataset_activo'], 'ventas.csv')
        r = self.client.get('/modulo-1/')
        self.assertContains(r, 'Elegí cuál usar')

    def test_vista_tiene_encabezado_y_tarjeta_importar(self):
        r = self.client.get('/modulo-1/')
        self.assertNotContains(r, 'class="breadcrumb')
        self.assertContains(r, 'Manejo y preparación de datos</p>')
        self.assertContains(r, 'Importar archivo')
        self.assertContains(r, 'name="activar" value="0"')

    def test_ningun_modulo_muestra_la_barra_superior(self):
        # each module starts with its title: no report button, active-file picker or upload bar
        for url in ('/modulo-1/', '/modulo-2/', '/modulo-2/frecuencias/', '/modulo-2/medidas/', '/modulo-3/',
                    '/modulo-3/descriptiva/', '/modulo-3/eventos/', '/modulo-3/conteo/', '/modulo-4/', '/modulo-5/', '/comparar/', '/parametrizar/'):
            r = self.client.get(url, follow=True)
            for texto in ('id="btnGenerarInforme"', 'Informe de Probabilidad', 'Cargar Archivo', 'Activo:',
                          'top-right-bar', 'contenedorInformeProbabilidad'):
                self.assertNotContains(r, texto, msg_prefix=url)

    def test_tcl_e_inferencia_ya_no_existen(self):
        for url in ('/modulo-6/', '/modulo-7/'):
            self.assertEqual(self.client.get(url).status_code, 404, url)
        html = self.client.get('/modulo-1/', follow=True).content.decode()
        self.assertNotIn('>TCL</a>', html)
        self.assertNotIn('>Inferencia</a>', html)
        self.assertIn('>Comparar Datasets</a>', html)
        self.assertIn('>Parametrizar</a>', html)

    def test_eliminar_archivo_lo_borra_y_vuelve_al_modulo(self):
        otro = os.path.join(self.ds_dir, 'otro.csv')
        df_ejemplo().to_csv(otro, index=False)
        r = self.client.post('/eliminar-dataset/', {'dataset_nombre': 'otro.csv'}, HTTP_REFERER='/modulo-1/')
        self.assertEqual(r.status_code, 302)
        self.assertEqual(r['Location'], '/modulo-1/')
        self.assertFalse(os.path.exists(otro))
        self.assertEqual(data_loader.listar_datasets(), ['ventas.csv'])
        r = self.client.get('/modulo-1/')
        self.assertContains(r, 'Archivo &quot;otro.csv&quot; eliminado.')

    def test_eliminar_el_archivo_en_uso_pasa_al_primero(self):
        df_ejemplo().to_csv(os.path.join(self.ds_dir, 'otro.csv'), index=False)
        self.client.post('/seleccionar-dataset/', {'dataset_nombre': 'ventas.csv'})
        self.client.post('/eliminar-dataset/', {'dataset_nombre': 'ventas.csv'}, HTTP_REFERER='/modulo-1/')
        self.assertFalse(os.path.exists(os.path.join(self.ds_dir, 'ventas.csv')))
        self.client.get('/modulo-1/')
        self.assertEqual(self.client.session['dataset_activo'], 'otro.csv')

    def test_eliminar_rechaza_nombres_fuera_de_la_lista_y_get(self):
        antes = sorted(os.listdir(self.ds_dir))
        for nombre in ['../manage.py', 'no_existe.csv', '']:
            self.client.post('/eliminar-dataset/', {'dataset_nombre': nombre}, HTTP_REFERER='/modulo-1/')
        r = self.client.get('/eliminar-dataset/')
        self.assertEqual(r.status_code, 405)
        self.assertEqual(sorted(os.listdir(self.ds_dir)), antes)
        self.assertTrue(os.path.exists(os.path.join(settings.BASE_DIR, 'manage.py')))

    def test_tarjeta_importar_tiene_boton_eliminar_con_confirmacion(self):
        r = self.client.get('/modulo-1/')
        self.assertContains(r, 'action="/eliminar-dataset/"')
        self.assertContains(r, 'confirm(')

    def _filas_tabla_armada(self, html):
        inicio = html.index('id="tablaTrabajo"')
        tabla = html[inicio:html.index('</table>', inicio)]
        cuerpo = tabla[tabla.index('<tbody>'):]
        return tabla, cuerpo.count('<tr')

    def test_boton_armar_tabla_y_modal_con_columnas_del_archivo(self):
        r = self.client.get('/modulo-1/')
        html = r.content.decode()
        self.assertIn('data-bs-target="#modalArmarTabla"', html)
        modal = html[html.index('id="modalArmarTabla"'):]
        for col in ['monto', 'items', 'tipo', 'nivel', 'fraude', 'sucursal']:
            self.assertIn(f'name="columnas" value="{col}"', modal)
        self.assertIn('name="top"', modal)
        self.assertIn('value="5"', modal)
        self.assertIn('min="1"', modal)
        self.assertIn('Cancelar', modal)
        self.assertIn('Aceptar', modal)
        self.assertNotIn('id="tablaTrabajo"', html)
        self.assertIn('id="btnArmarTabla"', html)
        # boton entre Importar archivo y Roles de las variables
        self.assertLess(html.index('Importar archivo'), html.index('#modalArmarTabla'))
        self.assertLess(html.index('#modalArmarTabla'), html.index('Roles de las variables'))

    def test_aceptar_arma_tabla_con_columnas_y_top_elegidos(self):
        r = self.client.post('/modulo-1/tabla/', {'columnas': ['monto', 'tipo'], 'top': '3'})
        self.assertEqual(r.status_code, 302)
        html = self.client.get('/modulo-1/').content.decode()
        tabla, filas = self._filas_tabla_armada(html)
        self.assertEqual(filas, 3)
        self.assertIn('<th>monto</th>', tabla)
        self.assertIn('<th>tipo</th>', tabla)
        self.assertNotIn('<th>fraude</th>', tabla)
        modal = html[html.index('id="modalArmarTabla"'):]
        self.assertIn('value="monto" checked', modal)
        self.assertIn('value="3"', modal)

    def test_tabla_de_trabajo_alineada_con_editar_y_eliminar(self):
        self.client.post('/modulo-1/tabla/', {'columnas': ['monto', 'tipo'], 'top': '3'})
        html = self.client.get('/modulo-1/').content.decode()
        self.assertIn('Tabla de trabajo', html)
        self.assertNotIn('Tabla armada', html)
        self.assertNotIn('id="btnArmarTabla"', html)
        self.assertIn('id="btnEditarTabla"', html)
        self.assertIn('action="/modulo-1/tabla/eliminar/"', html)
        self.assertIn('confirm(', html[html.index('action="/modulo-1/tabla/eliminar/"') - 300:])
        tabla, _ = self._filas_tabla_armada(html)
        self.assertNotIn('text-align: right', tabla)
        self.assertIn('table-responsive', html[html.index('Tabla de trabajo'):html.index('id="tablaTrabajo"')])

    def test_eliminar_tabla_vuelve_a_mostrar_armar_tabla_sin_borrar_archivo(self):
        self.client.post('/modulo-1/tabla/', {'columnas': ['monto'], 'top': '3'})
        r = self.client.post('/modulo-1/tabla/eliminar/')
        self.assertEqual(r.status_code, 302)
        html = self.client.get('/modulo-1/').content.decode()
        self.assertNotIn('id="tablaTrabajo"', html)
        self.assertIn('id="btnArmarTabla"', html)
        self.assertIn('Tabla de trabajo eliminada.', html)
        self.assertTrue(os.path.exists(os.path.join(self.ds_dir, 'ventas.csv')))
        modal = html[html.index('id="modalArmarTabla"'):]
        self.assertNotIn('checked', modal[:modal.index('name="top"')])
        self.assertEqual(self.client.get('/modulo-1/tabla/eliminar/').status_code, 405)

    def test_top_mayor_que_registros_muestra_todos_en_una_pagina(self):
        self.client.post('/modulo-1/tabla/', {'columnas': ['monto'], 'top': '1000'})
        html = self.client.get('/modulo-1/').content.decode()
        _, filas = self._filas_tabla_armada(html)
        self.assertEqual(filas, 31)
        self.assertIn('Mostrando 1–31 de 31 registros · página 1 de 1', html)
        self.assertNotIn('?pagina=', html)

    def test_top_es_registros_por_pagina_sobre_todo_el_archivo(self):
        self.client.post('/modulo-1/tabla/', {'columnas': ['monto'], 'top': '5'})
        html = self.client.get('/modulo-1/').content.decode()
        _, filas = self._filas_tabla_armada(html)
        self.assertEqual(filas, 5)
        self.assertIn('Mostrando 1–5 de 31 registros · página 1 de 7', html)
        self.assertIn('href="?pagina=2"', html)
        self.assertIn('href="?pagina=7"', html)
        self.assertNotIn('#tablaTrabajo"', html)
        html = self.client.get('/modulo-1/?pagina=5').content.decode()
        tabla, filas = self._filas_tabla_armada(html)
        self.assertEqual(filas, 5)
        self.assertIn('Mostrando 21–25 de 31 registros · página 5 de 7', html)
        self.assertIn('<td>30,5</td>', tabla)  # row 21 of the file (localized decimal)
        _, filas = self._filas_tabla_armada(self.client.get('/modulo-1/?pagina=7').content.decode())
        self.assertEqual(filas, 1)
        for pagina, esperado in [('99', 'página 7 de 7'), ('abc', 'página 1 de 7'), ('0', 'página 1 de 7')]:
            self.assertIn(esperado, self.client.get(f'/modulo-1/?pagina={pagina}').content.decode())

    def test_filtro_lista_solo_las_columnas_elegidas(self):
        self.client.post('/modulo-1/tabla/', {'columnas': ['monto', 'sucursal'], 'top': '5'})
        html = self.client.get('/modulo-1/').content.decode()
        form = html[html.index('id="formFiltroTabla"'):]
        form = form[:form.index('</form>')]
        self.assertIn('<option value="monto"', form)
        self.assertIn('<option value="sucursal"', form)
        self.assertNotIn('<option value="tipo"', form)
        self.assertIn('name="q"', form)
        self.assertIn('Buscar', form)

    def test_filtro_busca_parte_del_texto_en_todo_el_archivo_y_pagina_resultados(self):
        self.client.post('/modulo-1/tabla/', {'columnas': ['monto', 'sucursal'], 'top': '5'})
        html = self.client.get('/modulo-1/?col=sucursal&q=s1').content.decode()
        tabla, filas = self._filas_tabla_armada(html)
        self.assertEqual(filas, 5)
        self.assertIn('Mostrando 1–5 de 6 registros encontrados (de 31)', html)
        self.assertNotIn('<td>S0</td>', tabla)
        self.assertIn('href="?pagina=2&amp;col=sucursal&amp;q=s1"', html)
        self.assertIn('value="s1"', html)
        self.assertIn('<option value="sucursal" selected', html)
        _, filas = self._filas_tabla_armada(self.client.get('/modulo-1/?col=sucursal&q=s1&pagina=2').content.decode())
        self.assertEqual(filas, 1)

    def test_filtro_sin_resultados_y_columna_no_elegida(self):
        self.client.post('/modulo-1/tabla/', {'columnas': ['monto', 'sucursal'], 'top': '5'})
        html = self.client.get('/modulo-1/?col=sucursal&q=zzz').content.decode()
        _, filas = self._filas_tabla_armada(html)
        self.assertEqual(filas, 0)
        self.assertIn('No se encontraron registros', html)
        html = self.client.get('/modulo-1/?col=tipo&q=A').content.decode()
        self.assertIn('Mostrando 1–5 de 31 registros', html)

    def test_paginado_y_filtro_sin_recargar_la_pagina(self):
        self.client.post('/modulo-1/tabla/', {'columnas': ['monto'], 'top': '5'})
        html = self.client.get('/modulo-1/').content.decode()
        self.assertIn('id="cardTablaTrabajo"', html)
        self.assertIn("fetch(", html)

    def test_roles_parciales_no_muestran_aviso(self):
        self.client.post('/modulo-1/tabla/', {'columnas': ['monto', 'tipo', 'fraude', 'sucursal'], 'top': '5'})
        r = self.client.post('/modulo-1/roles/', {'asignar_X': 'monto', 'asignar_G': 'tipo',
                                                  'asignar_B': 'fraude', 'asignar_U': 'sucursal'})
        self.assertEqual(r.status_code, 302)
        html = self.client.get('/parametrizar/').content.decode()
        self.assertIn('Roles asignados.', html)
        self.assertNotIn('avisoRolesFaltantes', html)
        self.assertNotIn('Te falta asignar', html)
        inicio = html.index('id="cardRolesAsignados"')
        card = html[inicio:html.index('</table>', inicio)]
        self.assertEqual(card.count('Sin asignar'), 2)
        self.assertIn('<td>monto</td>', card)

    def test_modal_explica_que_top_es_por_pagina(self):
        html = self.client.get('/modulo-1/').content.decode()
        self.assertIn('registros por página', html[html.index('id="modalArmarTabla"'):])

    def test_armar_tabla_rechaza_datos_invalidos_sin_cambiar_lo_guardado(self):
        self.client.post('/modulo-1/tabla/', {'columnas': ['monto'], 'top': '2'})
        invalidos = [
            {'columnas': ['monto'], 'top': '0'},
            {'columnas': ['monto'], 'top': '-3'},
            {'columnas': ['monto'], 'top': 'abc'},
            {'columnas': ['monto'], 'top': ''},
            {'top': '4'},
            {'columnas': ['no_existe'], 'top': '4'},
        ]
        for datos in invalidos:
            r = self.client.post('/modulo-1/tabla/', datos)
            self.assertEqual(r.status_code, 302)
        r = self.client.get('/modulo-1/')
        html = r.content.decode()
        self.assertIn('Elegí al menos una columna', html)
        self.assertIn('número entero positivo', html)
        tabla, filas = self._filas_tabla_armada(html)
        self.assertEqual(filas, 2)
        self.assertIn('<th>monto</th>', tabla)

    def test_get_en_armar_tabla_no_esta_permitido(self):
        self.assertEqual(self.client.get('/modulo-1/tabla/').status_code, 405)

    # --- Roles sobre la tabla de trabajo (modal "Asignar roles") ---

    def _armar_tabla_trabajo(self, columnas=('monto', 'tipo', 'fraude', 'sucursal')):
        self.client.post('/modulo-1/tabla/', {'columnas': list(columnas), 'top': '5'})

    def test_registros_cuenta_vacios_de_las_columnas_elegidas(self):
        # 'tipo' has the text NA in one row, which pandas reads as null; blank text also counts
        df = df_ejemplo()
        df['sucursal'] = df['sucursal'].astype(object)
        df.loc[3, 'sucursal'] = '   '
        df.to_csv(os.path.join(self.ds_dir, 'ventas.csv'), index=False)
        self._armar_tabla_trabajo()
        r = self.client.get('/modulo-1/')
        self.assertEqual(r.context['tabla_vacios'], [
            {'columna': 'monto', 'vacios': 0, 'pct': 0.0},
            {'columna': 'tipo', 'vacios': 1, 'pct': 3.23},
            {'columna': 'fraude', 'vacios': 0, 'pct': 0.0},
            {'columna': 'sucursal', 'vacios': 1, 'pct': 3.23},
        ])
        html = r.content.decode()
        self.assertIn('<h3 class="h5 mb-0 fw-normal">Registros</h3>', html)
        self.assertNotIn('id="btnAsignarRoles"', html)  # S16: roles live in Parametrizar
        self.assertLess(html.index('id="cardTablaTrabajo"'), html.index('id="cardRegistros"'))
        self.assertLess(html.index('id="cardRegistros"'), html.index('id="seccionAnterior"'))

    def test_registros_va_despues_de_la_tabla_y_los_roles_quedan_en_parametrizar(self):
        self._armar_tabla_trabajo()
        self._asignar(X='monto')
        self.assertIn('id="cardRolesAsignados"', self._get_parametrizar())
        html = self.client.get('/modulo-1/').content.decode()
        self.assertNotIn('id="cardRolesAsignados"', html)
        self.assertLess(html.index('id="cardTablaTrabajo"'), html.index('id="cardRegistros"'))

    def test_registros_no_aparece_sin_tabla_de_trabajo(self):
        r = self.client.get('/modulo-1/')
        self.assertNotContains(r, 'id="cardRegistros"')

    def test_registros_cuenta_sobre_el_archivo_aunque_haya_busqueda(self):
        self._armar_tabla_trabajo()
        r = self.client.get('/modulo-1/', {'col': 'fraude', 'q': 'si'})
        self.assertEqual(r.context['tabla_vacios'][1], {'columna': 'tipo', 'vacios': 1, 'pct': 3.23})

    def _asignar(self, **roles):
        datos = {f'asignar_{r}': '' for r in 'XWGOBU'}
        datos.update({f'asignar_{r}': c for r, c in roles.items()})
        return self.client.post('/modulo-1/roles/', datos)

    def _get_parametrizar(self):
        return self.client.get('/parametrizar/').content.decode()

    def _modal_roles(self, html):
        inicio = html.index('id="modalAsignarRoles"')
        return html[inicio:html.index('</form>', inicio)]

    def _card_roles(self, html):
        inicio = html.index('id="cardRolesAsignados"')
        return html[inicio:html.index('</table>', inicio)]

    def test_roles_no_se_muestran_sin_tabla_de_trabajo(self):
        html = self._get_parametrizar()
        self.assertNotIn('id="btnAsignarRoles"', html)
        self.assertNotIn('id="modalAsignarRoles"', html)
        self.assertNotIn('id="cardRolesAsignados"', html)

    # --- S16: módulo Parametrizar (roles fuera de 1. Preparación) ---

    def _links_menu(self, html):
        menu = html[html.index('<ul class="nav flex-column">'):]
        menu = menu[:menu.index('</ul>')]
        return re.findall(r'<a class="([^"]*)" href="([^"]*)">([^<]*)</a>', menu)

    def test_parametrizar_es_el_ultimo_item_del_menu(self):
        self._armar_tabla_trabajo()
        for url in ('/modulo-1/', '/modulo-2/', '/modulo-2/frecuencias/', '/modulo-2/medidas/', '/parametrizar/'):
            links = self._links_menu(self.client.get(url).content.decode())
            clase, href, texto = links[-1]
            self.assertEqual((href, texto), ('/parametrizar/', 'Parametrizar'), url)
            self.assertEqual(links[-2][2], 'Comparar Datasets', url)
            self.assertEqual('active' in clase.split(), url == '/parametrizar/', url)
        activos = [t for c, h, t in self._links_menu(self._get_parametrizar()) if 'active' in c.split()]
        self.assertEqual(activos, ['Parametrizar'])

    def test_parametrizar_muestra_el_archivo_y_los_roles(self):
        self._armar_tabla_trabajo()
        r = self.client.get('/parametrizar/')
        self.assertEqual(r.status_code, 200)
        html = r.content.decode()
        self.assertIn('<h2 class="h4 fw-normal mb-1">Parametrizar</h2>', html)
        self.assertIn('id="archivoParametrizado">ventas.csv</span>', html)
        self.assertLess(html.index('id="archivoParametrizado"'), html.index('id="btnAsignarRoles"'))
        self.assertIn('id="modalAsignarRoles"', html)
        self.assertIn('action="/modulo-1/roles/"', html)
        self.assertIn('formRoles.reset()', html)  # the modal script moved with it
        self.assertNotIn('Primero armá tu tabla de trabajo', html)
        self.assertNotIn('id="cardTablaTrabajo"', html)
        self.assertNotIn('id="cardRegistros"', html)

    def test_parametrizar_marca_el_archivo_en_uso(self):
        df_ejemplo().to_csv(os.path.join(self.ds_dir, 'otro.csv'), index=False)
        self.client.post('/seleccionar-dataset/', {'dataset_nombre': 'otro.csv'})
        html = self._get_parametrizar()
        self.assertIn('id="archivoParametrizado">otro.csv</span>', html)
        self.assertNotIn('ventas.csv', html)

    def test_parametrizar_sin_tabla_de_trabajo_pide_armarla(self):
        html = self._get_parametrizar()
        self.assertIn('Primero armá tu tabla de trabajo en 1. Preparación.', html)
        self.assertIn('id="archivoParametrizado">ventas.csv</span>', html)
        for texto in ['id="btnAsignarRoles"', 'id="modalAsignarRoles"', 'id="cardRolesAsignados"']:
            self.assertNotIn(texto, html)
        os.remove(os.path.join(self.ds_dir, 'ventas.csv'))
        r = self.client.get('/parametrizar/')
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, 'Primero armá tu tabla de trabajo en 1. Preparación.')
        self.assertNotContains(r, 'id="archivoParametrizado"')

    def test_preparacion_ya_no_tiene_roles(self):
        self._armar_tabla_trabajo()
        self._asignar(X='monto')
        self._get_parametrizar()  # consume the success message
        r = self.client.get('/modulo-1/')
        html = r.content.decode()
        for texto in ['modalAsignarRoles', 'btnAsignarRoles', 'cardRolesAsignados', 'btnEditarRoles',
                      'formAsignarRoles', '/modulo-1/roles/', 'Roles asignados', '>Parametrizar</button>']:
            self.assertNotIn(texto, html)
        self.assertNotIn('roles_tabla', r.context)
        self.assertNotIn('tiene_roles', r.context)
        self.assertIn('id="seccionAnterior" class="d-none"', html)

    def test_modal_roles_lista_solo_columnas_de_la_tabla_y_explica_cada_rol(self):
        self._armar_tabla_trabajo()
        html = self._get_parametrizar()
        self.assertIn('id="btnAsignarRoles"', html)
        self.assertIn('data-bs-target="#modalAsignarRoles"', html)
        self.assertNotIn('id="cardRolesAsignados"', html)
        self.assertLess(html.index('id="archivoParametrizado"'), html.index('id="btnAsignarRoles"'))
        self.assertLess(html.index('id="btnAsignarRoles"'), html.index('id="modalAsignarRoles"'))
        modal = self._modal_roles(html)
        self.assertIn('modal-dialog-scrollable modal-lg', html[html.index('id="modalAsignarRoles"'):])
        self.assertIn('Asignar roles', modal)
        self.assertIn('id="btnAsignarRoles" data-bs-toggle="modal" data-bs-target="#modalAsignarRoles">Parametrizar</button>', html)
        self.assertIn('Elegí qué columna de tu tabla cumple cada papel.', modal)
        self.assertIn('action="/modulo-1/roles/"', html)
        for rol in 'XWGOBU':
            self.assertIn(f'name="asignar_{rol}"', modal)
            self.assertIn(f'id="asignar_{rol}"', modal)
        for col in ['monto', 'tipo', 'fraude', 'sucursal']:
            self.assertEqual(modal.count(f'<option value="{col}"'), 6)
        for col in ['nivel', 'items']:
            self.assertNotIn(f'value="{col}"', modal)
        self.assertEqual(modal.count('— elegir —'), 6)
        self.assertNotIn('selected', modal)
        for texto in ['Número continuo', 'promedio, desvío', 'peso al nacer',
                      'Número que se cuenta', 'días de internación',
                      'Grupo de 2 o 3 categorías', 'local / visitante',
                      'Categorías con orden', 'severidad de un bug',
                      'Sí / No', '2 % y 50 %', 'reingreso hospitalario',
                      'Lo que agrupa varias filas', 'día u hora', 'servidor',
                      'Cancelar', 'Aceptar']:
            self.assertIn(texto, modal)

    def test_aceptar_asigna_roles_y_muestra_tarjeta(self):
        self._armar_tabla_trabajo()
        r = self._asignar(X='monto', G='tipo', B='fraude', U='sucursal')
        self.assertEqual(r.status_code, 302)
        self.assertEqual(r['Location'], '/parametrizar/')
        html = self._get_parametrizar()
        self.assertIn('Roles asignados.', html)
        self.assertNotIn('id="btnAsignarRoles"', html)
        self.assertIn('id="btnEditarRoles"', html)
        self.assertIn('Editar roles', html)
        inicio = html.index('id="cardRolesAsignados"')
        self.assertIn('border-left: 4px solid #0d6efd', html[inicio:inicio + 400])
        self.assertIn('table-responsive', html[inicio:])
        card = self._card_roles(html)
        for texto in ['Roles asignados', '<th style="width: 60px;">Rol</th>', '<th>Tipo</th>', '<th>Uso</th>',
                      'Columna elegida',
                      '<td>monto</td>', '<td>tipo</td>', '<td>fraude</td>', '<td>sucursal</td>']:
            self.assertIn(texto, card)
        self.assertEqual(card.count('Sin asignar'), 2)
        self.assertIn('action="/modulo-1/roles/eliminar/"', html)
        self.assertIn("¿Seguro que querés eliminar los roles asignados? Tu tabla no se borra.", html)
        modal = self._modal_roles(html)
        self.assertEqual(modal.count(' selected'), 4)
        self.assertIn('<option value="monto" selected', modal)
        self.assertIn('<option value="sucursal" selected', modal)

    def test_asignar_roles_rechaza_datos_invalidos_sin_cambiar_lo_guardado(self):
        self._armar_tabla_trabajo()
        self._asignar(X='monto')
        self._get_parametrizar()  # consume the success message
        casos = [
            ({'X': 'nivel'}, 'La columna «nivel» no está en tu tabla de trabajo.'),
            ({'X': 'no_existe'}, 'La columna «no_existe» no está en tu tabla de trabajo.'),
            ({}, 'Elegí al menos una columna para algún rol.'),
        ]
        for roles, mensaje in casos:
            r = self._asignar(**roles)
            self.assertEqual(r.status_code, 302)
            self.assertEqual(r['Location'], '/parametrizar/')
            html = self._get_parametrizar()
            self.assertIn(mensaje, html)
            self.assertNotIn('Roles asignados.', html)
            card = self._card_roles(html)
            self.assertIn('<td>monto</td>', card)
            self.assertEqual(card.count('Sin asignar'), 5)

    def test_asignar_roles_sin_tabla_de_trabajo_es_error(self):
        r = self._asignar(X='monto')
        self.assertEqual(r.status_code, 302)
        self.assertEqual(r['Location'], '/parametrizar/')
        html = self._get_parametrizar()
        self.assertIn('Primero armá tu tabla de trabajo.', html)
        self.assertNotIn('id="cardRolesAsignados"', html)
        self.assertNotIn('roles_modulo1', self.client.session)
        self._armar_tabla_trabajo()
        html = self._get_parametrizar()
        self.assertIn('id="btnAsignarRoles"', html)
        self.assertNotIn('id="cardRolesAsignados"', html)

    def test_eliminar_roles_no_borra_archivo_ni_tabla(self):
        self._armar_tabla_trabajo()
        self._asignar(X='monto', U='sucursal')
        r = self.client.post('/modulo-1/roles/eliminar/')
        self.assertEqual(r.status_code, 302)
        self.assertEqual(r['Location'], '/parametrizar/')
        html = self._get_parametrizar()
        self.assertIn('Roles eliminados.', html)
        self.assertNotIn('id="cardRolesAsignados"', html)
        self.assertIn('id="btnAsignarRoles"', html)
        self.assertIn('id="tablaTrabajo"', self.client.get('/modulo-1/').content.decode())
        self.assertTrue(os.path.exists(os.path.join(self.ds_dir, 'ventas.csv')))
        self.assertNotIn('selected', self._modal_roles(html))
        self.assertEqual(self.client.get('/modulo-1/roles/').status_code, 405)
        self.assertEqual(self.client.get('/modulo-1/roles/eliminar/').status_code, 405)

    def test_rol_con_columna_quitada_de_la_tabla_queda_sin_asignar(self):
        self._armar_tabla_trabajo()
        self._asignar(X='monto', G='tipo')
        self._armar_tabla_trabajo(columnas=('tipo', 'fraude', 'sucursal'))
        html = self._get_parametrizar()
        card = self._card_roles(html)
        self.assertIn('<td>tipo</td>', card)
        self.assertNotIn('monto', card)
        self.assertEqual(card.count('Sin asignar'), 5)
        modal = self._modal_roles(html)
        self.assertNotIn('value="monto"', modal)
        self.assertEqual(modal.count(' selected'), 1)

    def test_modal_roles_es_opcional_y_explica_que_columna_elegir(self):
        self._armar_tabla_trabajo()
        modal = self._modal_roles(self._get_parametrizar())
        self.assertIn('Es opcional: asigná ahora los que puedas; el resto lo completás cuando lo necesites '
                      'en los módulos siguientes.', modal)
        self.assertEqual(modal.count('Elegí una columna'), 6)
        for texto in [
            'Elegí una columna numérica con decimales o medidas (en pandas: float64, o int64 si es una medida como la edad).',
            'Elegí una columna numérica entera que cuente algo (en pandas: int64).',
            'Elegí una columna de texto con solo 2 o 3 valores distintos (en pandas: object).',
            'Elegí una columna de texto con 3 o más valores que tengan un orden (en pandas: object; '
            'después se convierte en categoría ordenada).',
            'Elegí una columna con dos valores tipo sí / no (sí/no, 0/1, verdadero/falso), '
            'o una de la que se pueda sacar esa condición.',
            'Elegí una columna de texto o código que se repita en muchas filas (en pandas: object o int64).',
        ]:
            self.assertIn(texto, modal)

    def test_opciones_de_roles_muestran_solo_el_nombre_de_la_columna(self):
        self._armar_tabla_trabajo()
        modal = self._modal_roles(self._get_parametrizar())
        for col in ['monto', 'tipo', 'fraude', 'sucursal']:
            self.assertEqual(modal.count(f'<option value="{col}">{col}</option>'), 6)
        for etiqueta in ['— texto', '— número', ' valores<', ' valor<']:
            self.assertNotIn(etiqueta, modal)
        self._asignar(X='monto')
        modal = self._modal_roles(self._get_parametrizar())
        self.assertIn('<option value="monto" selected>monto</option>', modal)

    ROLES_TFI = [
        ('X', 'Cuantitativa continua', 'Descriptiva univariada y bivariada'),
        ('W', 'Cuantitativa discreta', 'Descriptiva, evidencia en Bayes'),
        ('G', 'Cualitativa nominal (2 o 3 categorías)', 'Contingencia, comparación de grupos, Bayes'),
        ('O', 'Cualitativa ordinal (3 o más categorías)',
         'Frecuencias acumuladas, partición para probabilidad total y Bayes'),
        ('B', 'Evento binario de interés (“éxito”)', 'Probabilidad, Bernoulli, binomial, hipergeométrica'),
        ('U', 'Unidad de agrupamiento', 'Conteos por unidad (PMF empírica, Poisson)'),
    ]

    def test_roles_respetan_tipo_y_uso_del_tfi_en_modal_y_tarjeta(self):
        self._armar_tabla_trabajo()
        modal = self._modal_roles(self._get_parametrizar())
        for rol, tipo, uso in self.ROLES_TFI:
            self.assertIn(f'<span class="badge bg-primary me-1">{rol}</span> <strong>{tipo}</strong>', modal)
            self.assertIn(f'<span class="fw-semibold">Uso:</span> {uso}', modal)
        # the plain-language expansion stays
        for texto in ['Número continuo (puede tener decimales).', 'Elegí una columna numérica entera',
                      'entre 2 % y 50 %', 'Ej.: cliente, sucursal, partido, servidor.']:
            self.assertIn(texto, modal)
        self._asignar(X='monto')
        card = self._card_roles(self._get_parametrizar())
        for rol, tipo, uso in self.ROLES_TFI:
            self.assertIn(f'<td><strong>{rol}</strong></td>', card)
            self.assertIn(f'<td class="small">{tipo}</td>', card)
            self.assertIn(f'<td class="small">{uso}</td>', card)

    def test_una_columna_puede_cumplir_varios_roles(self):
        self._armar_tabla_trabajo()
        r = self._asignar(X='monto', W='monto')
        self.assertEqual(r.status_code, 302)
        html = self._get_parametrizar()
        self.assertIn('Roles asignados.', html)
        self.assertNotIn('no puede cumplir dos roles', html)
        card = self._card_roles(html)
        self.assertEqual(card.count('<td>monto</td>'), 2)
        self.assertEqual(card.count('Sin asignar'), 4)
        modal = self._modal_roles(html)
        self.assertEqual(modal.count('<option value="monto" selected>'), 2)

    # --- Dimensiones del archivo original (modal en Importar archivo) ---

    def _fila_archivo(self, html, nombre):
        inicio = html.index(f'<td>{nombre}</td>')
        return html[inicio:html.index('</tr>', inicio)]

    def test_cada_archivo_tiene_boton_dimensiones_entre_uso_y_eliminar(self):
        with open(os.path.join(self.ds_dir, 'b.json'), 'w', encoding='utf-8') as f:
            f.write('[{"x": 1, "y": 2}, {"x": 3, "y": 4}]')
        self.client.post('/seleccionar-dataset/', {'dataset_nombre': 'ventas.csv'})
        html = self.client.get('/modulo-1/').content.decode()
        activa = self._fila_archivo(html, 'ventas.csv')
        boton = activa.index('data-archivo="ventas.csv"')
        self.assertLess(activa.index('En uso'), boton)
        self.assertLess(boton, activa.index('action="/eliminar-dataset/"'))
        self.assertIn('>Info</button>', activa)
        self.assertNotIn('>Dimensiones</button>', activa)
        self.assertIn('id="modalDimensionesTitulo">Info</h5>', html)
        otra = self._fila_archivo(html, 'b.json')
        boton = otra.index('data-archivo="b.json"')
        self.assertLess(otra.index('>Usar</button>'), boton)
        self.assertLess(boton, otra.index('action="/eliminar-dataset/"'))
        self.assertEqual(html.count('id="modalDimensiones"'), 1)
        self.assertIn('data-bs-target="#modalDimensiones"', activa)
        self.assertIn('data-url="/modulo-1/dimensiones/"', html)
        self.assertIn('encodeURIComponent(', html)
        self.assertIn('Cargando…', html)

    def test_tipos_de_dato_no_se_ven_en_importar_ni_en_tabla_de_trabajo(self):
        self._armar_tabla_trabajo()
        html = self.client.get('/modulo-1/').content.decode()
        importar = html[html.index('Importar archivo'):html.index('<!-- Armar tabla')]
        trabajo = html[html.index('id="cardTablaTrabajo"'):html.index('id="cardRegistros"')]
        for dtype in ['int64', 'float64', 'object']:
            self.assertNotIn(dtype, importar)
            self.assertNotIn(dtype, trabajo)

    def test_dimensiones_muestra_datos_del_archivo_original(self):
        self._armar_tabla_trabajo(columnas=('monto',))  # the work table does not limit the file data
        r = self.client.get('/modulo-1/dimensiones/', {'archivo': 'ventas.csv'})
        self.assertEqual(r.status_code, 200)
        html = r.content.decode()
        self.assertIn('ventas.csv', html)
        self.assertIn('pd.read_csv', html)
        self.assertIn('31 filas × 6 columnas', html)
        self.assertIn('<th>Columna</th><th>Tipo de dato</th>', html)
        for col, dtype in [('monto', 'float64'), ('items', 'int64'), ('tipo', 'object'),
                           ('nivel', 'object'), ('fraude', 'object'), ('sucursal', 'object')]:
            self.assertIn(f'<tr><td>{col}</td><td>{dtype}</td></tr>', html)
        for texto in ['Archivo', 'Leído con', 'Dimensiones']:
            self.assertIn(texto, html)
        self.assertNotIn('<html', html)

    def test_info_total_y_registros_con_nulos(self):
        html = self.client.get('/modulo-1/dimensiones/', {'archivo': 'ventas.csv'}).content.decode()
        self.assertIn('<dt class="col-sm-4">Total de registros</dt><dd class="col-sm-8">31</dd>', html)
        # 'tipo' holds the text NA in one row, which pandas reads as null
        self.assertIn('<dt class="col-sm-4">Registros con al menos un valor nulo</dt><dd class="col-sm-8">1</dd>', html)

    def _info(self, df):
        df.to_csv(os.path.join(self.ds_dir, 'personas.csv'), index=False)
        return self.client.get('/modulo-1/dimensiones/', {'archivo': 'personas.csv'}).content.decode()

    def test_info_usa_la_columna_id_cuando_existe(self):
        # ID 3 repeats; cuil 10 repeats too but is not used when there is an ID column
        html = self._info(pd.DataFrame({'ID': [1, 2, 3, 3, 3], 'cuil': [10, 10, 20, 21, 30]}))
        self.assertIn('<dt class="col-sm-4">Registros duplicados</dt><dd class="col-sm-8">Sí, 2 ', html)

    def test_info_id_sin_repetidos_informa_no(self):
        html = self._info(pd.DataFrame({'id': [1, 2, 3], 'cuil': [10, 10, 10]}))
        self.assertIn('<dt class="col-sm-4">Registros duplicados</dt><dd class="col-sm-8">No ', html)

    def test_info_sin_columna_id_usa_cuil(self):
        html = self._info(pd.DataFrame({'legajo': [1, 2, 3], 'cuil': [10, 10, 20]}))
        self.assertIn('<dt class="col-sm-4">Registros duplicados</dt><dd class="col-sm-8">Sí, 1 ', html)

    def test_info_sin_id_ni_cuil_muestra_guion_y_boton(self):
        html = self._info(pd.DataFrame({'legajo': [1, 1], 'x': [1, 2]}))
        self.assertIn('<dt class="col-sm-4">Registros duplicados</dt><dd class="col-sm-8">— ', html)
        self.assertIn('>Escoger columna de referencia</button>', html)

    def test_info_boton_escoger_columna_de_referencia(self):
        html = self._info(pd.DataFrame({'legajo': [1, 2], 'cuil': [10, 10]}))
        dd = html[html.index('Registros duplicados</dt>'):]
        dd = dd[:dd.index('</dd>')]
        self.assertIn('Sí, 1', dd)
        self.assertIn('data-bs-target="#modalReferencia"', dd)
        self.assertIn('data-columnas="[&quot;legajo&quot;, &quot;cuil&quot;]"', dd)
        self.assertIn('data-actual="[&quot;cuil&quot;]"', dd)
        self.assertIn('>Escoger columna de referencia</button>', dd)

    def test_info_con_referencia_elegida_cuenta_por_esa_columna(self):
        self._info(pd.DataFrame({'legajo': [1, 1, 1], 'cuil': [10, 20, 30]}))
        html = self.client.get('/modulo-1/dimensiones/',
                               {'archivo': 'personas.csv', 'referencia': 'legajo'}).content.decode()
        self.assertIn('<dd class="col-sm-8">Sí, 2 ', html)
        self.assertIn('data-actual="[&quot;legajo&quot;]"', html)

    def test_info_clave_compuesta_con_varias_columnas(self):
        # cuof repeats 3 times but with different people: only (cuof, persona) = (A, p1) repeats
        self._info(pd.DataFrame({'cuof': ['A', 'A', 'A', 'B'], 'persona': ['p1', 'p1', 'p2', 'p3']}))
        html = self.client.get('/modulo-1/dimensiones/',
                               {'archivo': 'personas.csv', 'referencia': ['cuof', 'persona']}).content.decode()
        self.assertIn('<dd class="col-sm-8">Sí, 1 ', html)
        self.assertIn('data-actual="[&quot;cuof&quot;, &quot;persona&quot;]"', html)
        html = self.client.get('/modulo-1/dimensiones/',
                               {'archivo': 'personas.csv', 'referencia': 'cuof'}).content.decode()
        self.assertIn('<dd class="col-sm-8">Sí, 2 ', html)

    def test_info_clave_compuesta_ignora_filas_con_la_clave_vacia(self):
        self._info(pd.DataFrame({'cuof': ['A', None, None], 'persona': ['p1', None, None]}))
        html = self.client.get('/modulo-1/dimensiones/',
                               {'archivo': 'personas.csv', 'referencia': ['cuof', 'persona']}).content.decode()
        self.assertIn('<dd class="col-sm-8">No ', html)

    def test_info_recuerda_la_referencia_elegida_por_archivo(self):
        self._info(pd.DataFrame({'cuof': ['A', 'A', 'A', 'B'], 'persona': ['p1', 'p1', 'p2', 'p3']}))
        self.client.get('/modulo-1/dimensiones/', {'archivo': 'personas.csv', 'referencia': ['cuof', 'persona']})
        html = self.client.get('/modulo-1/dimensiones/', {'archivo': 'personas.csv'}).content.decode()
        self.assertIn('<dd class="col-sm-8">Sí, 1 ', html)
        self.assertIn('data-actual="[&quot;cuof&quot;, &quot;persona&quot;]"', html)
        self.assertEqual(self.client.session['referencia_modulo1'], {'personas.csv': ['cuof', 'persona']})
        # another file keeps its own default
        html = self.client.get('/modulo-1/dimensiones/', {'archivo': 'ventas.csv'}).content.decode()
        self.assertIn('<dd class="col-sm-8">— ', html)

    def test_info_referencia_guardada_que_ya_no_existe_usa_el_defecto(self):
        self._info(pd.DataFrame({'cuof': ['A', 'A'], 'cuil': [1, 2]}))
        self.client.get('/modulo-1/dimensiones/', {'archivo': 'personas.csv', 'referencia': 'cuof'})
        self._info(pd.DataFrame({'otra': ['A', 'A'], 'cuil': [1, 2]}))  # file replaced without cuof
        html = self.client.get('/modulo-1/dimensiones/', {'archivo': 'personas.csv'}).content.decode()
        self.assertIn('<dd class="col-sm-8">No ', html)
        self.assertIn('data-actual="[&quot;cuil&quot;]"', html)

    def test_info_referencia_inexistente_se_ignora(self):
        self._info(pd.DataFrame({'legajo': [1, 1], 'cuil': [10, 20]}))
        html = self.client.get('/modulo-1/dimensiones/',
                               {'archivo': 'personas.csv', 'referencia': 'no_existe'}).content.decode()
        self.assertIn('<dd class="col-sm-8">No ', html)
        self.assertIn('data-actual="[&quot;cuil&quot;]"', html)

    def test_modal_referencia_con_aceptar_y_cancelar(self):
        html = self.client.get('/modulo-1/').content.decode()
        modal = html[html.index('id="modalReferencia"'):]
        modal = modal[:modal.index('<!-- Fin modal referencia -->')]
        self.assertIn('Escoger columna de referencia', modal)
        self.assertIn('id="listaReferencia"', modal)
        self.assertIn('Podés marcar más de una', modal)
        self.assertIn('id="btnAceptarReferencia"', modal)
        self.assertIn('>Aceptar</button>', modal)
        self.assertIn('>Cancelar</button>', modal)

    def test_dimensiones_de_otro_archivo_json(self):
        with open(os.path.join(self.ds_dir, 'b.json'), 'w', encoding='utf-8') as f:
            f.write('[{"x": 1, "y": "a"}, {"x": 3, "y": "b"}]')
        r = self.client.get('/modulo-1/dimensiones/', {'archivo': 'b.json'})
        self.assertEqual(r.status_code, 200)
        html = r.content.decode()
        self.assertIn('b.json', html)
        self.assertIn('pd.read_json', html)
        self.assertIn('2 filas × 2 columnas', html)
        self.assertIn('<tr><td>x</td><td>int64</td></tr>', html)
        self.assertIn('<tr><td>y</td><td>object</td></tr>', html)

    def test_dimensiones_rechaza_archivos_fuera_de_la_lista(self):
        for params in [{'archivo': '../manage.py'}, {'archivo': 'no_existe.csv'}, {'archivo': ''}, {}]:
            self.assertEqual(self.client.get('/modulo-1/dimensiones/', params).status_code, 404, params)

    def test_dimensiones_de_archivo_ilegible_muestra_error(self):
        with open(os.path.join(self.ds_dir, 'roto.csv'), 'w', encoding='utf-8') as f:
            f.write('solo\n1\n')
        r = self.client.get('/modulo-1/dimensiones/', {'archivo': 'roto.csv'})
        self.assertEqual(r.status_code, 422)
        self.assertIn('No se pudo leer el archivo.', r.content.decode())
        self.assertNotIn('filas ×', r.content.decode())

    def test_seccion_anterior_queda_oculta_sin_borrarse(self):
        html = self.client.get('/modulo-1/').content.decode()
        self.assertIn('id="seccionAnterior" class="d-none"', html)
        anterior = html[html.index('id="seccionAnterior"'):]
        self.assertIn('name="rol_X"', anterior)
        self.assertIn('<h3 class="h5">Guardado</h3>', anterior)

    def test_modulo_sin_archivos_muestra_carga(self):
        os.remove(os.path.join(self.ds_dir, 'ventas.csv'))
        r = self.client.get('/modulo-1/')
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, 'name="archivo_csv"')

    # --- Registros: protocolo de la guía (Clase 2) sobre la tabla de trabajo ---

    COLS_EMPLEADOS = ('id_empleado', 'edad', 'antiguedad', 'area', 'salario')

    def _usar_empleados(self, columnas=COLS_EMPLEADOS):
        df_empleados().to_csv(os.path.join(self.ds_dir, 'ventas.csv'), index=False)
        self._armar_tabla_trabajo(columnas=columnas)

    def _bytes_archivo(self):
        with open(os.path.join(self.ds_dir, 'ventas.csv'), 'rb') as f:
            return f.read()

    def _card_registros(self, html):
        inicio = html.index('id="cardRegistros"')
        return html[inicio:html.index('id="cardCategorias"', inicio)]

    def _card_categorias(self, html):
        inicio = html.index('id="cardCategorias"')
        return html[inicio:html.index('id="cardClasificacion"', inicio)]

    def _card_clasificacion(self, html):
        inicio = html.index('id="cardClasificacion"')
        return html[inicio:html.index('id="modalArmarTabla"', inicio)]

    def _guardar_clasificacion(self, tipos):
        # one 'Escoger' per column: {column: type or list of types}
        r = None
        for col, elegidos in tipos.items():
            elegidos = [elegidos] if isinstance(elegidos, str) else list(elegidos)
            r = self.client.post('/modulo-1/clasificacion/', {'columna': col, 'tipo_estadistico': elegidos})
        return r

    def _guardar_registros(self, tipos=None, reglas=None):
        # 'tipos' belong to the Clasificación de variables section; reglas to Registros
        r = self._guardar_clasificacion(tipos) if tipos is not None else None
        if r is not None and reglas is None:
            return r
        reglas = reglas or []
        datos = {
            'regla_a': [r[0] for r in reglas], 'regla_op': [r[1] for r in reglas],
            'regla_b': [r[2] for r in reglas], 'regla_ajuste': [r[3] for r in reglas],
        }
        return self.client.post('/modulo-1/registros/', datos)

    def _guardar_validos(self):
        return self._guardar_registros(
            tipos={'id_empleado': 'Identificador', 'area': 'Cualitativa nominal'},
            reglas=[('antiguedad', '<=', 'edad', '-18')])

    def test_registros_guia_detecta_sin_configurar(self):
        self._usar_empleados()
        r = self.client.get('/modulo-1/')
        reg = r.context['registros']
        # S7: dtype of each work-table column, no statistical type chosen yet
        self.assertEqual([(t['columna'], t['dtype'], t['tipos']) for t in reg['tipos']], [
            ('id_empleado', 'int64', []), ('edad', 'int64', []), ('antiguedad', 'int64', []),
            ('area', 'object', []), ('salario', 'float64', [])])
        self.assertEqual(reg['tipos_opciones'], ['Identificador', 'Cualitativa nominal', 'Cualitativa ordinal',
                                                 'Cuantitativa discreta', 'Cuantitativa continua'])
        # duplicates and repeated IDs were removed from Registros (user decision)
        self.assertNotIn('duplicados', reg)
        self.assertNotIn('ids', reg)
        # S13: Rangos is no longer part of Registros
        self.assertNotIn('rangos', reg)
        # S5: categories that differ only in case or spaces
        self.assertEqual(reg['categorias'], [{
            'columna': 'area', 'python': 5, 'conceptuales': 2,
            'grupos': [{'normalizada': 'desarrollo',
                        'variantes': ['DESARROLLO', 'Desarrollo', 'Desarrollo ', 'desarrollo'], 'n': 4}]}])
        self.assertEqual(reg['reglas'], [])
        html = r.content.decode()
        card = self._card_registros(html)
        self.assertLess(html.index('id="tablaRegistros"'), html.index('id="formRegistros"'))
        self.assertLess(html.index('id="formRegistros"'), html.index('id="seccionAnterior"'))
        self.assertIn('id="seccionAnterior" class="d-none"', html)
        for texto in ['Duplicados exactos', 'IDs repetidos', 'Duplicado exacto ≠ ID repetido',
                      'name="id_columna"', 'verDuplicados', 'verIds']:
            self.assertNotIn(texto, card)
        self.assertNotIn('Tipo computacional', card)
        self.assertNotIn('name="tipo_estadistico"', card)
        for texto in ['Validación entre columnas', 'action="/modulo-1/registros/"', '>Guardar</button>']:
            self.assertIn(texto, card)
        # S17: categorías inconsistentes has its own card right below Registros
        categorias = self._card_categorias(html)
        for texto in ['Categorías inconsistentes', '<code>«Desarrollo »</code>',
                      'Python ve 5 categorías; conceptualmente son 2.']:
            self.assertIn(texto, categorias)
            self.assertNotIn(texto, card)
        self.assertEqual(card.count('>Guardar</button>'), 1)
        for texto in ['Rangos', 'name="rango_min"', 'name="rango_max"', 'verRango']:
            self.assertNotIn(texto, card)
        clasif = self._card_clasificacion(html)
        self.assertLess(html.index('id="cardRegistros"'), html.index('id="cardClasificacion"'))
        self.assertIn('<h3 class="h5 mb-0 fw-normal">Clasificación de variables</h3>', clasif)
        self.assertEqual(clasif.count('>Escoger</button>'), 5)
        self.assertEqual(clasif.count('<span class="me-2">—</span>'), 5)  # nothing chosen yet
        self.assertNotIn('<select', clasif)
        fila = clasif[clasif.index('<td>edad</td>'):]
        fila = fila[:fila.index('</tr>')]
        # the button sits alone in its own last column
        self.assertIn('<td><span class="me-2">—</span></td>', fila)
        self.assertIn('<td class="text-end">', fila)
        self.assertLess(fila.index('<span class="me-2">'), fila.index('<td class="text-end">'))
        self.assertLess(fila.index('<td class="text-end">'), fila.index('>Escoger</button>'))
        self.assertIn('action="/modulo-1/clasificacion/"', clasif)
        self.assertNotIn('>Guardar</button>', clasif)
        for texto in ['Tipo computacional', 'Tipo estadístico', 'Identificador', 'Cualitativa nominal',
                      'Cualitativa ordinal', 'Cuantitativa discreta', 'Cuantitativa continua',
                      'Categorías sin orden', 'Categorías con un orden', 'Números que se cuentan',
                      'Números que se miden', 'Sugeridas de tu tabla']:
            self.assertIn(texto, clasif)
        self.assertNotIn('<form', card[card.index('id="formRegistros"'):])

    def test_guardar_registros_no_borra_la_clasificacion_y_viceversa(self):
        self._usar_empleados()
        self._guardar_clasificacion({'area': 'Cualitativa nominal'})
        self._guardar_registros(reglas=[('antiguedad', '<=', 'edad', '-18')])
        reg = self.client.get('/modulo-1/').context['registros']
        self.assertEqual({t['columna']: t['tipos'] for t in reg['tipos']}['area'], ['Cualitativa nominal'])
        self._guardar_clasificacion({'edad': 'Cuantitativa discreta'})
        r = self.client.get('/modulo-1/')
        reg = r.context['registros']
        self.assertEqual([g['texto'] for g in reg['reglas']], ['antiguedad <= edad + (-18)'])
        self.assertEqual({t['columna']: t['tipos'] for t in reg['tipos']},
                         {'id_empleado': [], 'edad': ['Cuantitativa discreta'], 'antiguedad': [],
                          'area': ['Cualitativa nominal'], 'salario': []})
        self.assertIn('Clasificación guardada.', r.content.decode())

    def test_clasificacion_propone_identificador_del_archivo_si_no_esta_en_tu_tabla(self):
        self._usar_empleados(columnas=('edad', 'area'))
        sug = self.client.get('/modulo-1/').context['registros']['sugerencias']
        self.assertEqual(sug[0], {**sug[0], 'tipo': 'Identificador',
                                  'columnas': ['id_empleado (en el archivo, no en tu tabla)']})

    def test_clasificacion_sin_columna_rol(self):
        self._usar_empleados()
        self._asignar(X='salario')
        r = self.client.get('/modulo-1/')
        self.assertNotIn('roles', r.context['registros']['tipos'][0])
        self.assertNotIn('<th>Rol</th>', self._card_clasificacion(r.content.decode()))

    def test_clasificacion_sugiere_columnas_de_tu_tabla_por_tipo(self):
        df = df_empleados()
        df['inicio'] = ['01/02/2020'] * len(df)  # dates are suggested as ordinal and as continuous
        df.to_csv(os.path.join(self.ds_dir, 'ventas.csv'), index=False)
        self._armar_tabla_trabajo(columnas=self.COLS_EMPLEADOS + ('inicio',))
        r = self.client.get('/modulo-1/')
        self.assertEqual([(s['tipo'], s['columnas']) for s in r.context['registros']['sugerencias']], [
            ('Identificador', ['id_empleado']),
            ('Cualitativa nominal', ['area']),
            ('Cualitativa ordinal', ['edad (agrupada en rangos)', 'antiguedad (agrupada en rangos)',
                                     'area (si sus categorías tienen orden)', 'salario (agrupada en rangos)',
                                     'inicio (fecha: para ordenar)']),
            ('Cuantitativa discreta', ['edad', 'antiguedad']),
            ('Cuantitativa continua', ['edad', 'antiguedad', 'salario', 'inicio (fecha: para medir duraciones)'])])
        # every type gets a proposal: no dashes
        self.assertTrue(all(s['columnas'] for s in r.context['registros']['sugerencias']))
        # every work-table column appears in at least one type
        texto = ' '.join(c for s in r.context['registros']['sugerencias'] for c in s['columnas'])
        for col in self.COLS_EMPLEADOS + ('inicio',):
            self.assertIn(col, texto)
        ref = self._card_clasificacion(r.content.decode())
        ref = ref[ref.index('id="tablaReferenciaTipos"'):]
        ref = ref[:ref.index('</table>')]
        self.assertIn('<th>Sugeridas de tu tabla</th>', ref)
        self.assertIn('<td class="small">edad, antiguedad</td>', ref)
        self.assertNotIn('—', ref)
        self.assertNotIn('ausencias', ref)  # generic examples are gone

    def test_clasificacion_una_columna_puede_tener_varios_tipos(self):
        self._usar_empleados()
        r = self._guardar_clasificacion({'edad': ['Cuantitativa discreta', 'Cuantitativa continua']})
        self.assertEqual(r.status_code, 302)
        r = self.client.get('/modulo-1/')
        edad = next(t for t in r.context['registros']['tipos'] if t['columna'] == 'edad')
        self.assertEqual(edad['tipos'], ['Cuantitativa discreta', 'Cuantitativa continua'])
        self.assertIn('<span class="me-2">Cuantitativa discreta, Cuantitativa continua</span>',
                      self._card_clasificacion(r.content.decode()))
        self.assertIn('Clasificación guardada.', r.content.decode())

    def test_clasificacion_escoger_sin_marcar_vuelve_a_la_rayita(self):
        self._usar_empleados()
        self._guardar_clasificacion({'edad': 'Cuantitativa discreta'})
        self._guardar_clasificacion({'edad': []})
        edad = next(t for t in self.client.get('/modulo-1/').context['registros']['tipos']
                    if t['columna'] == 'edad')
        self.assertEqual(edad['tipos'], [])

    def test_clasificacion_no_deja_tipos_que_no_corresponden_al_tipo_de_dato(self):
        self._usar_empleados()
        df = df_empleados()
        df['salario'] = [100.5, np.nan, 300.25, np.nan, 500.0, 500.0]  # with decimals
        df.to_csv(os.path.join(self.ds_dir, 'ventas.csv'), index=False)
        self._guardar_clasificacion({'area': 'Cualitativa nominal'})
        self.client.get('/modulo-1/')  # consume the message
        casos = [
            ({'area': ['Cuantitativa discreta']},
             'No se puede asignar «Cuantitativa discreta» a «area»: es texto (object).'),
            ({'area': ['Cualitativa ordinal', 'Cuantitativa continua']},
             'No se puede asignar «Cuantitativa continua» a «area»: es texto (object).'),
            ({'salario': ['Cuantitativa discreta']},
             'No se puede asignar «Cuantitativa discreta» a «salario»: tiene decimales (float64).'),
            ({'edad': ['Rarísima']}, 'El tipo «Rarísima» no es válido.'),
            ({'nivel': ['Identificador']}, 'La columna «nivel» no está en tu tabla de trabajo.'),
        ]
        for datos, mensaje in casos:
            self._guardar_clasificacion(datos)
            r = self.client.get('/modulo-1/')
            self.assertIn(mensaje, r.content.decode(), datos)
            self.assertEqual({t['columna']: t['tipos'] for t in r.context['registros']['tipos']},
                             {'id_empleado': [], 'edad': [], 'antiguedad': [], 'area': ['Cualitativa nominal'],
                              'salario': []}, datos)

    def test_clasificacion_fecha_puede_ser_continua_u_ordinal_y_no_identificador(self):
        df = df_empleados()
        df['inicio'] = ['01/02/2020', '15/03/2019', '01/01/4000', '10/10/2010', '05/05/2015', '05/05/2015']
        df.to_csv(os.path.join(self.ds_dir, 'ventas.csv'), index=False)
        self._armar_tabla_trabajo(columnas=('edad', 'inicio'))
        inicio = next(t for t in self.client.get('/modulo-1/').context['registros']['tipos']
                      if t['columna'] == 'inicio')
        self.assertEqual(inicio['permitidos'], ['Cualitativa ordinal', 'Cuantitativa continua'])
        self._guardar_clasificacion({'inicio': ['Cualitativa ordinal', 'Cuantitativa continua']})
        self._guardar_clasificacion({'inicio': ['Identificador']})
        r = self.client.get('/modulo-1/')
        self.assertIn('No se puede asignar «Identificador» a «inicio»: es una fecha.', r.content.decode())
        inicio = next(t for t in r.context['registros']['tipos'] if t['columna'] == 'inicio')
        self.assertEqual(inicio['tipos'], ['Cualitativa ordinal', 'Cuantitativa continua'])

    def test_clasificacion_escoger_tiene_los_tipos_permitidos_de_cada_columna(self):
        self._usar_empleados()
        df = df_empleados()
        df['salario'] = [100.5, np.nan, 300.25, np.nan, 500.0, 500.0]  # with decimals
        df.to_csv(os.path.join(self.ds_dir, 'ventas.csv'), index=False)
        r = self.client.get('/modulo-1/')
        permitidos = {t['columna']: t['permitidos'] for t in r.context['registros']['tipos']}
        todos = ['Identificador', 'Cualitativa nominal', 'Cualitativa ordinal',
                 'Cuantitativa discreta', 'Cuantitativa continua']
        self.assertEqual(permitidos['edad'], todos)
        self.assertEqual(permitidos['area'], ['Identificador', 'Cualitativa nominal', 'Cualitativa ordinal'])
        self.assertEqual(permitidos['salario'], ['Cualitativa ordinal', 'Cuantitativa continua'])
        clasif = self._card_clasificacion(r.content.decode())
        self.assertIn('data-columna="area"', clasif)
        self.assertIn('data-permitidos="[&quot;Identificador&quot;, &quot;Cualitativa nominal&quot;, '
                      '&quot;Cualitativa ordinal&quot;]"', clasif)
        html = r.content.decode()
        modal = html[html.index('id="modalTipos"'):]
        modal = modal[:modal.index('<!-- Fin modal tipos -->')]
        for texto in ['action="/modulo-1/clasificacion/"', 'name="columna"', 'id="listaTipos"',
                      '>Aceptar</button>', '>Cancelar</button>']:
            self.assertIn(texto, modal)

    def test_guardar_clasificacion_sin_tabla_y_get_no_permitido(self):
        r = self._guardar_clasificacion({'monto': 'Identificador'})
        self.assertEqual(r.status_code, 302)
        self.assertIn('Primero armá tu tabla de trabajo.', self.client.get('/modulo-1/').content.decode())
        self.assertEqual(self.client.get('/modulo-1/clasificacion/').status_code, 405)

    def test_registros_usa_solo_columnas_de_la_tabla_e_ignora_la_busqueda(self):
        self._usar_empleados(columnas=('salario',))
        r = self.client.get('/modulo-1/', {'col': 'salario', 'q': '500'})
        reg = r.context['registros']
        self.assertEqual([t['columna'] for t in reg['tipos']], ['salario'])
        self.assertEqual(reg['columnas_numericas'], ['salario'])
        self.assertEqual(reg['categorias'], [])
        self.assertIn('No hay columnas de texto en tu tabla.', self._card_categorias(r.content.decode()))
        card = self._card_registros(r.content.decode())
        self.assertIn('value="salario"', card)
        self.assertNotIn('value="edad"', card)
        self.assertNotIn('value="area"', card)

    def test_registros_guardar_configura_reglas_y_tipos(self):
        self._usar_empleados()
        antes = self._bytes_archivo()
        r = self._guardar_validos()
        self.assertEqual(r.status_code, 302)
        self.assertEqual(r['Location'], '/modulo-1/')
        self.assertIn('ventas.csv', self.client.session['registros_modulo1'])
        r = self.client.get('/modulo-1/')
        reg = r.context['registros']
        self.assertEqual(len(reg['reglas']), 1)
        regla = reg['reglas'][0]
        self.assertEqual((regla['texto'], regla['n']), ('antiguedad <= edad + (-18)', 1))
        self.assertEqual(regla['detalle']['filas'], [[3, 22, 15, 'DESARROLLO', 300.0]])
        self.assertEqual({t['columna']: t['tipos'] for t in reg['tipos']}, {
            'id_empleado': ['Identificador'], 'edad': [], 'antiguedad': [], 'area': ['Cualitativa nominal'],
            'salario': []})
        html = r.content.decode()
        self.assertIn('Registros guardados.', html)
        card = self._card_registros(html)
        self.assertIn('<span class="me-2">Identificador</span>', self._card_clasificacion(html))
        for texto in ['name="regla_ajuste" value="-18"', 'No cumplen antiguedad &lt;= edad + (-18)',
                      'data-bs-target="#verRegla1"']:
            self.assertIn(texto, card)
        self.assertEqual(card.count('name="regla_a"'), 2)  # saved rule plus one empty row
        self.assertEqual(self._bytes_archivo(), antes)

    def test_registros_sin_rangos_y_guardar_ignora_campos_de_rango(self):
        # S13: no Rangos UI in the card; posted rango_* fields are not read, rules are still saved
        self._usar_empleados()
        r = self.client.post('/modulo-1/registros/', {
            'rango_columna': ['edad'], 'rango_min': ['abc'], 'rango_max': ['65'],
            'regla_a': ['antiguedad'], 'regla_op': ['<='], 'regla_b': ['edad'], 'regla_ajuste': ['-18']})
        self.assertEqual(r.status_code, 302)
        self.assertEqual(self.client.session['registros_modulo1']['ventas.csv'],
                         {'reglas': [{'a': 'antiguedad', 'op': '<=', 'b': 'edad', 'ajuste': -18.0}]})
        r = self.client.get('/modulo-1/')
        html = r.content.decode()
        self.assertIn('Registros guardados.', html)
        self.assertNotIn('no es un número', html)
        reg = r.context['registros']
        self.assertNotIn('rangos', reg)
        self.assertEqual([(g['texto'], g['n']) for g in reg['reglas']], [('antiguedad <= edad + (-18)', 1)])
        card = self._card_registros(html)
        for texto in ['Rangos', 'Fuera de rango', 'name="rango_columna"', 'name="rango_min"',
                      'name="rango_max"', 'tablaRangosRegistros', 'verRango']:
            self.assertNotIn(texto, card)
            self.assertNotIn(texto, self._card_categorias(html))
        for texto in ['Validación entre columnas', 'Filas repetidas',
                      'name="regla_a"', '>Guardar</button>']:
            self.assertIn(texto, card)
        self.assertIn('Categorías inconsistentes', self._card_categorias(html))

    def test_categorias_inconsistentes_en_su_propia_tarjeta_debajo_de_registros(self):
        self._usar_empleados()
        html = self.client.get('/modulo-1/').content.decode()
        self.assertLess(html.index('id="cardRegistros"'), html.index('id="cardCategorias"'))
        self.assertLess(html.index('id="cardCategorias"'), html.index('id="cardClasificacion"'))
        registros = self._card_registros(html)
        for texto in ['Categorías inconsistentes', 'Python ve', 'está escrita de']:
            self.assertNotIn(texto, registros)
        categorias = self._card_categorias(html)
        self.assertIn('<h3 class="h5 mb-0 fw-normal">Categorías inconsistentes</h3>', categorias)
        self.assertIn('border-left: 4px solid #0d6efd', categorias)
        for texto in ['<strong>area</strong>: Python ve 5 categorías; conceptualmente son 2.',
                      '«desarrollo» está escrita de 4 formas (4 registros):',
                      '<code>«DESARROLLO»</code>', '<code>«Desarrollo »</code>']:
            self.assertIn(texto, categorias)
        self.assertEqual(categorias.count('Categorías inconsistentes'), 1)
        for texto in ['<form', '<input', '<select', '<button']:
            self.assertNotIn(texto, categorias)

    def test_registros_rechaza_datos_invalidos_sin_cambiar_lo_guardado(self):
        self._usar_empleados()
        self._guardar_validos()
        self.client.get('/modulo-1/')  # consume the success message
        antes = self._bytes_archivo()
        guardado = self.client.get('/modulo-1/').context['registros']
        casos = [
            ({'reglas': [('area', '<=', 'edad', '0')]}, 'La columna «area» no es numérica.'),
            ({'reglas': [('no_existe', '<=', 'edad', '0')]}, 'La columna «no_existe» no está en tu tabla de trabajo.'),
            ({'reglas': [('antiguedad', '=>', 'edad', '0')]}, 'El operador «=&gt;» no es válido.'),
            ({'reglas': [('antiguedad', '<=', 'nivel', '0')]}, 'La columna «nivel» no está en tu tabla de trabajo.'),
            ({'reglas': [('antiguedad', '<=', 'edad', 'x')]}, 'El ajuste de la regla 1 no es un número: «x».'),
            ({'reglas': [('antiguedad', '<=', '', '0')]}, 'Completá las dos columnas de la regla 1.'),
            ({'tipos': {'edad': 'Rarísima'}}, 'El tipo «Rarísima» no es válido.'),
            ({'tipos': {'nivel': 'Identificador'}}, 'La columna «nivel» no está en tu tabla de trabajo.'),
        ]
        for datos, mensaje in casos:
            r = self._guardar_registros(**datos)
            self.assertEqual(r.status_code, 302)
            r = self.client.get('/modulo-1/')
            html = r.content.decode()
            self.assertIn(mensaje, html, datos)
            self.assertNotIn('Registros guardados.', html)
            self.assertEqual(r.context['registros'], guardado, datos)
        self.assertEqual(self._bytes_archivo(), antes)

    def test_registros_ignora_ajustes_de_columnas_quitadas_de_la_tabla(self):
        self._usar_empleados()
        self._guardar_validos()
        self._armar_tabla_trabajo(columnas=('antiguedad', 'area', 'salario'))
        r = self.client.get('/modulo-1/')
        reg = r.context['registros']
        self.assertEqual(reg['reglas'], [])
        self.assertEqual({t['columna']: t['tipos'] for t in reg['tipos']},
                         {'antiguedad': [], 'area': ['Cualitativa nominal'], 'salario': []})
        self.assertEqual(reg['columnas_numericas'], ['antiguedad', 'salario'])
        card = self._card_registros(r.content.decode())
        self.assertNotIn('value="edad"', card)
        self.assertNotIn('value="id_empleado"', card)
        self.assertNotIn('data-bs-target="#verRegla1"', card)

    def test_registros_ver_muestra_hasta_20_filas(self):
        self._armar_tabla_trabajo(columnas=('items', 'tipo'))  # a column named 'items' must not break the template
        self._guardar_registros(reglas=[('items', '<', 'items', '0')])  # every row breaks the rule
        r = self.client.get('/modulo-1/')
        regla = r.context['registros']['reglas'][0]
        self.assertEqual(regla['n'], 31)
        self.assertEqual((regla['detalle']['total'], regla['detalle']['mostradas']), (31, 20))
        self.assertEqual(len(regla['detalle']['filas']), 20)
        card = self._card_registros(r.content.decode())
        ver = card[card.index('id="verRegla1"'):]
        ver = ver[:ver.index('</table>')]
        self.assertIn('<th>items</th>', ver)
        self.assertEqual(ver[ver.index('<tbody>'):].count('<tr'), 20)
        self.assertIn('Se muestran 20 de 31', card)
        self._armar_tabla_trabajo(columnas=('monto', 'tipo'))
        card = self._card_registros(self.client.get('/modulo-1/').content.decode())
        self.assertNotIn('Se muestran', card)

    def test_guardar_registros_sin_tabla_es_error_y_get_no_permitido(self):
        r = self._guardar_registros(reglas=[('monto', '<=', 'items', '0')])
        self.assertEqual(r.status_code, 302)
        html = self.client.get('/modulo-1/').content.decode()
        self.assertIn('Primero armá tu tabla de trabajo.', html)
        self.assertNotIn('registros_modulo1', self.client.session)
        self.assertEqual(self.client.get('/modulo-1/registros/').status_code, 405)

    # --- S14-S15: una sola fuente y botones con la forma de "Importar" ---

    BOTON_IMPORTAR = ['padding: 0.375rem 1.5rem !important;', 'font-size: 1rem !important;',
                      'line-height: 1.5 !important;', 'font-weight: 600 !important;',
                      'border-radius: var(--bs-border-radius) !important;']
    AZUL = 'linear-gradient(135deg, #3b82f6 0%, #2563eb 55%, #1d4ed8 100%)'

    def _regla_css(self, html, selector):
        estilo = html[html.index('<style>'):html.index('</style>')]
        regla = estilo[estilo.index(f'\n        {selector} {{'):]
        return regla[:regla.index('}')]

    def test_fuente_unica_plus_jakarta_sans_en_todo_el_sistema(self):
        self._armar_tabla_trabajo()
        for url in ('/', '/modulo-1/', '/modulo-2/'):
            html = self.client.get(url).content.decode()
            for texto in ['IBM Plex Mono', 'IBM+Plex+Mono', 'Special Elite', 'Special+Elite', 'Courier']:
                self.assertFalse(texto in html, (url, texto))
            self.assertEqual(re.findall(r'[:,]\s*monospace', html), [], url)  # no monospace font value
            self.assertIn('family=Plus+Jakarta+Sans', html, url)
            familias = re.findall(r'font-family:\s*([^;}]+)', html)
            self.assertTrue(familias, url)
            for familia in familias:
                self.assertTrue(familia.strip().startswith("'Plus Jakarta Sans'"), (url, familia))
        html = self.client.get('/modulo-1/').content.decode()
        self.assertIn("--bs-font-monospace: 'Plus Jakarta Sans', sans-serif;", html)
        self.assertIn("Chart.defaults.font.family = \"'Plus Jakarta Sans', sans-serif\";", html)
        # only the family changes: code and table numbers keep their size
        numeros = self._regla_css(html, '.table td:not(:first-child), .font-mono, code')
        self.assertIn('font-size: 0.86rem;', numeros)
        self.assertIn('font-variant-numeric: tabular-nums;', numeros)

    def test_botones_con_forma_de_importar_azules_y_cancelar_en_rojo(self):
        self._armar_tabla_trabajo()
        html = self.client.get('/modulo-1/').content.decode()
        forma = self._regla_css(html, '.btn')
        for decl in self.BOTON_IMPORTAR:
            self.assertIn(decl, forma)
        color = self._regla_css(html, '.btn, .btn-primary')
        self.assertIn(f'background: {self.AZUL} !important;', color)
        self.assertIn('color: #ffffff !important;', color)
        rojo = self._regla_css(html, '.btn.btn-cancelar')
        self.assertIn('background: linear-gradient(135deg, #ef4444 0%, #dc2626 55%, #b91c1c 100%) !important;', rojo)
        self.assertIn('class="btn btn-primary text-nowrap px-4" type="submit">Importar</button>', html)
        cancelar = re.findall(r'<button[^>]*>Cancelar</button>', html)
        self.assertEqual(len(cancelar), 3)  # the roles modal moved to Parametrizar (S16)
        for boton in cancelar:
            self.assertIn('btn-cancelar', boton)
        eliminar = re.findall(r'<button[^>]*>Eliminar</button>', html)
        self.assertEqual(len(eliminar), 2)  # archivo + tabla de trabajo
        for boton in eliminar:
            self.assertIn('btn-cancelar', boton)
        self.assertEqual(html.count('btn-cancelar"'), 5)  # only Cancelar and Eliminar are red
        # Parametrizar: Cancelar of the roles modal and Eliminar of the roles card stay red
        self._asignar(X='monto')
        html = self._get_parametrizar()
        for texto in ('Cancelar', 'Eliminar'):
            botones = re.findall(rf'<button[^>]*>{texto}</button>', html)
            self.assertEqual(len(botones), 1, texto)
            self.assertIn('btn-cancelar', botones[0])
        self.assertEqual(html.count('btn-cancelar"'), 2)
        # the modal X keeps its own look
        self.assertNotIn('.btn-close', html[html.index('<style>'):html.index('</style>')])

    def test_bienvenida_ingresar_con_forma_de_importar(self):
        html = self.client.get('/').content.decode()
        regla = self._regla_css(html, '.btn-ingresar')
        for decl in [d.replace(' !important', '') for d in self.BOTON_IMPORTAR]:
            self.assertIn(decl, regla)
        self.assertIn(f'background: {self.AZUL};', regla)
        self.assertIn('color: #ffffff;', regla)
        self.assertIn("font-family: 'Plus Jakarta Sans'", regla)
        self.assertIn('class="btn-ingresar" id="btnIngresar">INGRESAR</a>', html)

    # --- Limpieza (S10-S12): filas repetidas, completar con S/N, descripción de columnas ---

    def _total_tabla(self):
        return self.client.get('/modulo-1/').context['tabla_info']['total']

    def _total_unidad2(self):
        return self.client.get('/modulo-2/').context['filtros']['valores_actuales']['registros_totales']

    def test_ocultar_filas_repetidas_por_identificador_y_volver_a_mostrar(self):
        self._armar_tabla_trabajo()
        self._guardar_clasificacion({'sucursal': 'Identificador'})
        original = self._bytes_archivo()
        card = self._card_registros(self.client.get('/modulo-1/').content.decode())
        self.assertIn('26 filas repetidas', card)
        self.assertIn('Ocultar filas repetidas', card)
        self.assertEqual(self._total_tabla(), 31)

        r = self.client.post('/modulo-1/repetidas/')
        self.assertEqual(r.status_code, 302)
        card = self._card_registros(self.client.get('/modulo-1/').content.decode())
        self.assertIn('Mostrar filas repetidas', card)
        self.assertNotIn('Ocultar filas repetidas', card)
        self.assertEqual(self._total_tabla(), 5)
        self.assertEqual(self._total_unidad2(), 5)
        self.assertEqual(self._bytes_archivo(), original)

        self.client.post('/modulo-1/repetidas/')
        self.assertEqual(self._total_tabla(), 31)
        self.assertEqual(self._total_unidad2(), 31)

    def test_filas_repetidas_no_cuenta_identificadores_vacios(self):
        df = pd.DataFrame({'cuof': ['A', 'A', None, None, '  ', '  ', 'B']})
        self.assertEqual(fn.filas_repetidas(df, ['cuof']).tolist(),
                         [False, True, False, False, False, False, False])

    def test_filas_repetidas_sin_identificador_pide_marcarlo(self):
        self._armar_tabla_trabajo()
        card = self._card_registros(self.client.get('/modulo-1/').content.decode())
        self.assertIn('Marcá una columna como Identificador', card)
        self.assertNotIn('Ocultar filas repetidas', card)
        self.client.post('/modulo-1/repetidas/')
        html = self.client.get('/modulo-1/').content.decode()
        self.assertIn('Marcá una columna como Identificador', html)
        self.assertEqual(self._total_tabla(), 31)
        self.assertNotIn('limpieza_modulo1', self.client.session)

    def test_completar_con_sn_texto_y_guion_numeros(self):
        df = df_ejemplo()
        df.loc[3, 'monto'] = np.nan
        df.to_csv(os.path.join(self.ds_dir, 'ventas.csv'), index=False)
        self._armar_tabla_trabajo(columnas=('monto', 'tipo'))
        original = self._bytes_archivo()
        self.assertIn('Completar con S/N', self._card_registros(self.client.get('/modulo-1/').content.decode()))

        r = self.client.post('/modulo-1/completar-sn/')
        self.assertEqual(r.status_code, 302)
        ctx = self.client.get('/modulo-1/').context
        self.assertEqual([v['vacios'] for v in ctx['tabla_vacios']], [0, 0])
        filas = ctx['tabla_filas']
        self.assertEqual(filas[1][1], 'S/N')
        self.assertEqual(filas[3][0], '-')
        self.assertEqual(self.client.get('/modulo-2/').status_code, 200)
        self.assertEqual(self._bytes_archivo(), original)
        self.assertNotIn('Completar con S/N', self._card_registros(self.client.get('/modulo-1/').content.decode()))

    def test_armar_tabla_guarda_y_muestra_descripcion_de_columnas(self):
        self.client.post('/modulo-1/tabla/', {
            'columnas': ['monto', 'sucursal'], 'top': '5',
            'desc_columna': ['monto', 'tipo', 'sucursal'],
            'descripcion': ['monto de la venta', 'no elegida', ''],
        })
        sel = self.client.session['tabla_modulo1']['ventas.csv']
        self.assertEqual(sel['descripciones'], {'monto': 'monto de la venta'})
        html = self.client.get('/modulo-1/').content.decode()
        tabla = html[html.index('id="tablaTrabajo"'):]
        self.assertIn('monto de la venta', tabla[:tabla.index('</thead>')])
        self.assertIn('<th>sucursal</th>', tabla)
        modal = html[html.index('id="modalArmarTabla"'):]
        self.assertIn('value="monto de la venta"', modal)


class PanelPrincipalTests(TestCase):
    """Panel principal: import files, choose which one to use and see all its data."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.patch = mock.patch.object(data_loader, 'DATASETS_DIR', self.tmp)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _csv(self, nombre, filas):
        pd.DataFrame({'id': range(1, filas + 1), 'valor': [f'v{i}' for i in range(1, filas + 1)]}).to_csv(
            os.path.join(self.tmp, nombre), index=False)

    def test_sin_archivos_muestra_importar(self):
        html = self.client.get('/dashboard/').content.decode()
        self.assertIn('action="/subir-dataset/"', html)
        self.assertIn('name="archivo_csv"', html)
        self.assertIn('Todavía no hay archivos', html)

    def test_lista_archivos_y_permite_elegir(self):
        self._csv('a.csv', 3)
        self._csv('b.csv', 3)
        html = self.client.get('/dashboard/').content.decode()
        self.assertIn('action="/seleccionar-dataset/"', html)
        self.assertIn('value="b.csv"', html)
        self.assertIn('En uso', html)

    def test_elegir_archivo_vuelve_al_panel_y_lo_muestra(self):
        self._csv('a.csv', 3)
        self._csv('b.csv', 3)
        r = self.client.post('/seleccionar-dataset/', {'dataset_nombre': 'b.csv'}, HTTP_REFERER='/dashboard/')
        self.assertRedirects(r, '/dashboard/')
        self.assertEqual(self.client.session['dataset_activo'], 'b.csv')

    def test_muestra_todos_los_datos_paginados(self):
        self._csv('a.csv', 120)
        html = self.client.get('/dashboard/').content.decode()
        self.assertIn('<td>v1</td>', html)
        self.assertIn('<td>v50</td>', html)
        self.assertNotIn('<td>v51</td>', html)
        self.assertIn('Mostrando 1–50 de 120 registros', html)
        self.assertIn('página 1 de 3', html)
        html = self.client.get('/dashboard/?pagina=3').content.decode()
        self.assertIn('<td>v120</td>', html)
        self.assertNotIn('<td>v100</td>', html)
        self.assertIn('Mostrando 101–120 de 120 registros', html)

    def test_pagina_invalida_vuelve_a_la_primera(self):
        self._csv('a.csv', 60)
        html = self.client.get('/dashboard/?pagina=xx').content.decode()
        self.assertIn('Mostrando 1–50 de 60 registros', html)
