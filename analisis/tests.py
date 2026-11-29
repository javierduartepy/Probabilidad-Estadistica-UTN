import os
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


def df_fechas():
    """df_ejemplo plus a date column 'hasta' with sentinel dates (01/01/4000 = sin fecha de fin)."""
    df = df_ejemplo()
    hasta = ['01/01/4000' if i % 10 == 1 else '31/12/2024' for i in range(len(df))]
    hasta[3] = 'pendiente'    # not a date
    hasta[7] = '01/01/1800'   # year < 1900: suggested as sentinel too
    df['hasta'] = hasta       # row 30 keeps duplicating row 5 ('31/12/2024')
    return df


class FechasTests(TestCase):
    def test_detectar_fechas_centinela_cuenta_valores_sin_modificar(self):
        serie = df_fechas()['hasta']
        copia = serie.copy()
        self.assertEqual(fn.detectar_fechas_centinela(serie), {'01/01/4000': 3, '01/01/1800': 1})
        pd.testing.assert_series_equal(serie, copia)

    def test_detectar_fechas_centinela_sin_fechas_es_vacio(self):
        df = df_ejemplo()
        for c in ['tipo', 'nivel', 'fraude', 'sucursal']:
            self.assertEqual(fn.detectar_fechas_centinela(df[c]), {}, c)
        self.assertEqual(fn.detectar_fechas_centinela(pd.Series(['31/12/2024', '15/03/2023'])), {})

    def test_preparar_convierte_fechas_y_centinelas_a_nat(self):
        df = df_fechas()
        df_pob, bitacora = fn.preparar(df, config_ejemplo(fechas=['hasta'], fechas_centinela=[' 01/01/4000 ']))
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df_pob['hasta']))
        self.assertEqual(str(df_pob['hasta'].dtype), 'datetime64[ns]')
        # rows 0-2 are dropped by the role filters: sentinels 11 and 21 and 'pendiente' (row 3) remain as NaT
        self.assertEqual(int(df_pob['hasta'].isna().sum()), 3)
        self.assertEqual(int((df_pob['hasta'] == pd.Timestamp(2024, 12, 31)).sum()), 23)
        self.assertEqual(int((df_pob['hasta'] == pd.Timestamp(1800, 1, 1)).sum()), 1)
        pasos = [p for p in bitacora if 'fecha' in p['paso']]
        self.assertEqual(len(pasos), 1)
        self.assertEqual(pasos[0]['paso'], 'Columnas de fecha → datetime')
        self.assertEqual(pasos[0]['detalle'], 'hasta: 3 fechas centinela → NaT, 1 no interpretables → NaT')
        self.assertEqual((pasos[0]['filas_antes'], pasos[0]['filas_despues'], pasos[0]['eliminadas']), (30, 30, 0))
        self.assertEqual(len(df_pob), 27)
        self.assertEqual(df['hasta'].tolist(), df_fechas()['hasta'].tolist())  # input not modified

    def test_preparar_fechas_sin_centinelas_solo_convierte(self):
        df_pob, bitacora = fn.preparar(df_fechas(), config_ejemplo(fechas=['hasta']))
        paso = next(p for p in bitacora if 'fecha' in p['paso'])
        self.assertEqual(paso['detalle'], 'hasta: 0 fechas centinela → NaT, 4 no interpretables → NaT')
        self.assertEqual(str(df_pob['hasta'].dtype), 'datetime64[ns]')

    def test_preparar_columna_de_fecha_inexistente(self):
        with self.assertRaisesMessage(ValueError, "La columna de fecha 'no_existe' no existe en la base."):
            fn.preparar(df_fechas(), config_ejemplo(fechas=['no_existe']))

    def test_preparar_sin_config_de_fechas_no_cambia(self):
        df_pob, bitacora = fn.preparar(df_fechas(), config_ejemplo())
        self.assertEqual(df_pob['hasta'].dtype, object)
        self.assertIn('01/01/4000', df_pob['hasta'].tolist())
        self.assertFalse(any('fecha' in p['paso'] for p in bitacora))
        _, vacia = fn.preparar(df_fechas(), config_ejemplo(fechas=[], fechas_centinela=[]))
        self.assertEqual(vacia, bitacora)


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
    def test_faltantes_solo_columnas_con_vacios(self):
        self.assertEqual(fn.faltantes(df_empleados()),
                         [{'columna': 'salario', 'nulos': 2, 'pct': 33.33}])

    def test_faltantes_sin_vacios_es_lista_vacia(self):
        self.assertEqual(fn.faltantes(df_empleados().drop(columns='salario')), [])

    def test_ids_repetidos_distinto_de_duplicado_exacto(self):
        df = df_empleados()
        self.assertEqual(int(df.duplicated().sum()), 1)
        res = fn.ids_repetidos(df, 'id_empleado')
        self.assertEqual(res['n'], 2)
        self.assertEqual(res['filas']['id_empleado'].tolist(), [3, 3, 5, 5])

    def test_ids_repetidos_columna_inexistente(self):
        with self.assertRaises(ValueError):
            fn.ids_repetidos(df_empleados(), 'no_existe')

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
        fn.faltantes(df)
        fn.ids_repetidos(df, 'id_empleado')
        fn.fuera_de_rango(df, 'edad', 18, 65)
        fn.categorias_inconsistentes(df['area'])
        fn.inconsistencias_entre(df, 'antiguedad', '<=', 'edad', -18)
        pd.testing.assert_frame_equal(df, copia)


class InspeccionVistaTests(TestCase):
    """Inspection card of module 1: rules configured on screen, per active file."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.ds_dir = os.path.join(self.tmp, 'datasets')
        os.makedirs(self.ds_dir)
        df_empleados().to_csv(os.path.join(self.ds_dir, 'empleados.csv'), index=False)
        self.patch = mock.patch.object(data_loader, 'DATASETS_DIR', self.ds_dir)
        self.patch.start()
        self.client.post('/seleccionar-dataset/', {'dataset_nombre': 'empleados.csv'})

    def tearDown(self):
        self.patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _reglas(self, **extra):
        datos = {'id_columna': 'id_empleado',
                 'rango_col': ['edad', ''], 'rango_min': ['18', ''], 'rango_max': ['65', ''],
                 'cruce_a': ['antiguedad'], 'cruce_op': ['<='], 'cruce_b': ['edad'], 'cruce_ajuste': ['-18']}
        datos.update(extra)
        return self.client.post('/modulo-1/reglas/', datos)

    def test_sin_reglas_muestra_lo_que_no_depende_de_reglas(self):
        r = self.client.get('/modulo-1/')
        g = r.context['guia']
        self.assertEqual((g['filas'], g['columnas']), (6, 5))
        self.assertEqual(g['faltantes'], [{'columna': 'salario', 'nulos': 2, 'pct': 33.33}])
        self.assertEqual(g['duplicados_exactos'], 1)
        self.assertEqual(g['duplicados']['total'], 2)  # both copies are listed
        self.assertIsNone(g['ids'])
        self.assertEqual(g['rangos'], [])
        self.assertEqual(g['cruces'], [])
        cat = g['categorias'][0]
        self.assertEqual((cat['columna'], cat['distintos'], cat['conceptuales']), ('area', 5, 2))
        self.assertContains(r, 'Reporte inicial de calidad')

    def test_guardar_reglas_y_ver_resultados(self):
        r = self._reglas()
        self.assertEqual(r.status_code, 302)
        g = self.client.get('/modulo-1/').context['guia']
        self.assertEqual(g['ids']['columna'], 'id_empleado')
        self.assertEqual(g['ids']['n'], 2)
        self.assertEqual(len(g['rangos']), 1)
        self.assertEqual(g['rangos'][0]['regla'], 'edad entre 18 y 65')
        self.assertEqual(g['rangos'][0]['tabla']['total'], 1)
        self.assertEqual(g['cruces'][0]['regla'], 'antiguedad <= edad - 18')
        self.assertEqual(g['cruces'][0]['tabla']['total'], 1)

    def test_numero_invalido_no_guarda_reglas(self):
        self._reglas()
        r = self._reglas(rango_min=['abc', ''])
        self.assertEqual(r.status_code, 302)
        r = self.client.get('/modulo-1/')
        self.assertContains(r, 'no es un número')
        self.assertEqual(r.context['guia']['rangos'][0]['regla'], 'edad entre 18 y 65')

    def test_columna_inexistente_no_guarda_reglas(self):
        r = self._reglas(id_columna='no_existe')
        self.assertEqual(r.status_code, 302)
        r = self.client.get('/modulo-1/')
        self.assertContains(r, 'no_existe')
        self.assertIsNone(r.context['guia']['ids'])

    def test_rango_sin_limites_es_error(self):
        self._reglas(rango_min=['', ''], rango_max=['', ''])
        r = self.client.get('/modulo-1/')
        self.assertContains(r, 'al menos un límite')
        self.assertIsNone(r.context['guia']['ids'])

    def test_eliminar_reglas(self):
        self._reglas()
        self.client.post('/modulo-1/reglas/eliminar/')
        g = self.client.get('/modulo-1/').context['guia']
        self.assertIsNone(g['ids'])
        self.assertEqual(g['rangos'], [])

    def test_reporte_sin_fechas_centinela(self):
        r = self.client.get('/modulo-1/')
        self.assertEqual(r.context['guia']['fechas_centinela'], [])
        html = r.content.decode()
        reporte = html[html.index('id="tablaReporte"'):html.index('id="modalReglas"')]
        self.assertIn('<td>Fechas centinela</td>', reporte)
        fila = reporte[reporte.index('<td>Fechas centinela</td>'):]
        self.assertIn('✅ Ninguna', fila[:fila.index('</tr>')])

    def test_inspeccion_no_modifica_el_archivo(self):
        ruta = os.path.join(self.ds_dir, 'empleados.csv')
        with open(ruta, 'rb') as f:
            antes = f.read()
        self._reglas()
        self.client.get('/modulo-1/')
        with open(ruta, 'rb') as f:
            self.assertEqual(f.read(), antes)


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

    def _asignar_roles(self, **cambios):
        roles = dict(config_ejemplo()['roles'], **cambios)
        self.client.post('/modulo-1/tabla/', {'columnas': list(df_ejemplo().columns), 'top': '5'})
        self.client.post('/modulo-1/roles/', {f'asignar_{r}': c for r, c in roles.items()})

    def _post_config(self, **extra):
        self._asignar_roles()
        datos = {}
        datos.update({
            'b_exito': 'si',
            'o_orden': '\n'.join(ORDEN_O),
            'codigos_nan': '99, -9, NA',
            'duplicados': 'eliminar',
            'w_bins': '3',
            'unidad_analisis': 'Una transacción',
        })
        datos.update(extra)
        return self.client.post('/modulo-1/', datos)

    def test_get_sin_roles_pide_asignar_los_seis_roles(self):
        r = self.client.get('/modulo-1/')
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, 'Preparación')
        self.assertContains(r, 'Manejo y preparación de datos')
        self.assertContains(r, 'read_csv')
        self.assertContains(r, 'Asigná los seis roles')
        self.assertNotContains(r, 'name="b_exito"')
        self.assertNotContains(r, 'Tabla de calidad')

    def test_con_los_seis_roles_muestra_opciones_visibles(self):
        self._asignar_roles()
        r = self.client.get('/modulo-1/')
        self.assertContains(r, 'name="b_exito"')
        self.assertNotContains(r, 'id="seccionAnterior"')
        self.assertNotContains(r, 'Asigná los seis roles')

    def test_post_sin_los_seis_roles_no_prepara(self):
        self.client.post('/modulo-1/tabla/', {'columnas': ['monto'], 'top': '5'})
        self.client.post('/modulo-1/roles/', {'asignar_X': 'monto'})
        r = self.client.post('/modulo-1/', {'b_exito': 'si', 'o_orden': '\n'.join(ORDEN_O)})
        self.assertEqual(r.status_code, 302)
        r = self.client.get('/modulo-1/')
        self.assertContains(r, 'Asigná los seis roles')
        self.assertFalse(os.path.exists(os.path.join(self.datos_dir, 'ventas_df_pob.csv')))

    def test_los_roles_salen_del_modal_no_del_post(self):
        self._post_config(rol_X='tipo')
        r = self.client.get('/modulo-1/')
        self.assertEqual(r.context['data']['calidad'][0]['variable'], 'monto')

    def test_cambiar_roles_en_el_modal_reprocesa(self):
        self._post_config()
        self._asignar_roles(X='items')
        r = self.client.get('/modulo-1/')
        self.assertEqual(r.context['data']['calidad'][0]['variable'], 'items')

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
        # O scale that matches no value of the O column -> empty population -> assert fails
        self._post_config(o_orden='a\nb\nc')
        r = self.client.get('/modulo-1/')
        self.assertContains(r, 'No se pudo preparar')
        self.assertFalse(os.path.exists(os.path.join(self.datos_dir, 'ventas_df_pob.csv')))

    # --- Fechas y fechas centinela (consigna 3: pd.to_datetime) ---

    def _usar_df_fechas(self):
        df_fechas().to_csv(os.path.join(self.ds_dir, 'ventas.csv'), index=False)

    def test_post_con_fechas_convierte_y_muestra_datetime(self):
        self._usar_df_fechas()
        r = self._post_config(fechas=['hasta'], fechas_centinela='01/01/4000')
        self.assertEqual(r.status_code, 302)
        r = self.client.get('/modulo-1/')
        data = r.context['data']
        self.assertNotIn('error', data)
        self.assertEqual(data['config']['fechas'], ['hasta'])
        self.assertEqual(data['config']['fechas_centinela'], ['01/01/4000'])
        self.assertEqual(data['form']['fechas'], ['hasta'])
        self.assertEqual(data['form']['fechas_centinela'], '01/01/4000')
        self.assertIn({'columna': 'hasta', 'dtype': 'datetime64[ns]'}, data['tipos_finales'])
        limpieza = {p['paso']: p['detalle'] for p in data['bitacora_limpieza']}
        self.assertEqual(limpieza['Columnas de fecha → datetime'],
                         'hasta: 3 fechas centinela → NaT, 1 no interpretables → NaT')
        self.assertFalse(any('fecha' in p['paso'] for p in data['bitacora_filtros']))
        html = r.content.decode()
        self.assertIn('<td><code>hasta</code></td><td>datetime64[ns]</td>', html)
        form = html[html.index('id="formRoles"'):]
        form = form[:form.index('</form>')]
        self.assertIn('<option value="hasta" selected>hasta</option>', form)
        self.assertIn('<option value="monto">monto</option>', form)
        self.assertIn('name="fechas_centinela"', form)
        self.assertIn('value="01/01/4000"', form)
        exportado = pd.read_csv(os.path.join(self.datos_dir, 'ventas_df_pob.csv'))
        self.assertEqual(int(exportado['hasta'].isna().sum()), 3)

    def test_fechas_no_ofrecidas_por_el_formulario_se_descartan(self):
        self._usar_df_fechas()
        self._post_config(fechas=['hasta', 'no_existe'], fechas_centinela='01/01/4000')
        data = self.client.get('/modulo-1/').context['data']
        self.assertNotIn('error', data)
        self.assertEqual(data['form']['fechas'], ['hasta'])
        self.assertIn({'columna': 'hasta', 'dtype': 'datetime64[ns]'}, data['tipos_finales'])

    def test_opciones_sugieren_fechas_centinela(self):
        self._usar_df_fechas()
        self._asignar_roles()
        r = self.client.get('/modulo-1/')
        self.assertEqual(r.context['data']['fechas_sugeridas'], '01/01/4000, 01/01/1800')
        self.assertIsNone(r.context['data']['form']['fechas_centinela'])
        html = r.content.decode()
        form = html[html.index('id="formRoles"'):]
        form = form[:form.index('</form>')]
        self.assertIn('name="fechas"', form)
        self.assertIn('multiple', form[form.index('name="fechas"') - 200:form.index('name="fechas"') + 200])
        self.assertIn('value="01/01/4000, 01/01/1800"', form)
        self.assertIn('01/01/4000 suele significar «sin fecha de fin»', form)
        self.assertNotIn('<option value="hasta" selected', form)

    def test_post_sin_fechas_no_convierte(self):
        self._usar_df_fechas()
        self._post_config()
        data = self.client.get('/modulo-1/').context['data']
        self.assertNotIn('error', data)
        self.assertEqual(data['config']['fechas'], [])
        self.assertEqual(data['config']['fechas_centinela'], [])
        self.assertEqual(data['form']['fechas_centinela'], '')
        self.assertNotIn('hasta', [t['columna'] for t in data['tipos_finales']])
        self.assertFalse(any('fecha' in p['paso'] for p in data['bitacora']))

    def test_reporte_de_calidad_lista_fechas_centinela(self):
        self._usar_df_fechas()
        r = self.client.get('/modulo-1/')
        self.assertEqual(r.context['guia']['fechas_centinela'],
                         [{'columna': 'hasta', 'valores': {'01/01/4000': 3, '01/01/1800': 1}}])
        html = r.content.decode()
        reporte = html[html.index('id="tablaReporte"'):html.index('id="modalReglas"')]
        fila = reporte[reporte.index('<td>Fechas centinela</td>'):]
        fila = fila[:fila.index('</tr>')]
        self.assertIn('⚠️ <code>hasta</code>', fila)
        self.assertIn('01/01/4000', fila)
        self.assertIn('01/01/1800', fila)
        with open(os.path.join(self.ds_dir, 'ventas.csv'), 'rb') as f:
            antes = f.read()
        self.client.get('/modulo-1/')
        with open(os.path.join(self.ds_dir, 'ventas.csv'), 'rb') as f:
            self.assertEqual(f.read(), antes)

    def test_navegacion_muestra_modulos_en_una_palabra(self):
        r = self.client.get('/modulo-1/')
        for etiqueta in ['1. Preparación', '2. Descriptiva', '3. Probabilidad', '4. Bayes', '5. Modelos']:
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

    def test_modulo1_no_muestra_la_barra_superior(self):
        r = self.client.get('/modulo-1/')
        self.assertNotContains(r, 'id="btnGenerarInforme"')
        self.assertNotContains(r, 'Cargar Archivo')
        self.assertNotContains(r, 'Activo:')
        r = self.client.get('/modulo-2/')
        self.assertContains(r, 'id="btnGenerarInforme"')
        self.assertContains(r, 'Cargar Archivo')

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
        self.assertLess(html.index('#modalArmarTabla'), html.index('id="seccionPreparacion"'))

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
        html = self.client.get('/modulo-1/').content.decode()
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

    def _asignar(self, **roles):
        datos = {f'asignar_{r}': '' for r in 'XWGOBU'}
        datos.update({f'asignar_{r}': c for r, c in roles.items()})
        return self.client.post('/modulo-1/roles/', datos)

    def _modal_roles(self, html):
        inicio = html.index('id="modalAsignarRoles"')
        return html[inicio:html.index('</form>', inicio)]

    def _card_roles(self, html):
        inicio = html.index('id="cardRolesAsignados"')
        return html[inicio:html.index('</table>', inicio)]

    def test_roles_no_se_muestran_sin_tabla_de_trabajo(self):
        html = self.client.get('/modulo-1/').content.decode()
        self.assertNotIn('id="btnAsignarRoles"', html)
        self.assertNotIn('id="modalAsignarRoles"', html)
        self.assertNotIn('id="cardRolesAsignados"', html)

    def test_modal_roles_lista_solo_columnas_de_la_tabla_y_explica_cada_rol(self):
        self._armar_tabla_trabajo()
        html = self.client.get('/modulo-1/').content.decode()
        self.assertIn('id="btnAsignarRoles"', html)
        self.assertIn('data-bs-target="#modalAsignarRoles"', html)
        self.assertNotIn('id="cardRolesAsignados"', html)
        self.assertLess(html.index('id="cardTablaTrabajo"'), html.index('id="btnAsignarRoles"'))
        self.assertLess(html.index('id="btnAsignarRoles"'), html.index('id="seccionPreparacion"'))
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
        self.assertEqual(r['Location'], '/modulo-1/')
        html = self.client.get('/modulo-1/').content.decode()
        self.assertIn('Roles asignados.', html)
        self.assertNotIn('id="btnAsignarRoles"', html)
        self.assertIn('id="btnEditarRoles"', html)
        self.assertIn('Editar roles', html)
        inicio = html.index('id="cardRolesAsignados"')
        self.assertIn('border-left: 4px solid #0d6efd', html[inicio:inicio + 400])
        self.assertIn('table-responsive', html[inicio:])
        card = self._card_roles(html)
        for texto in ['Roles asignados', '<th style="width: 60px;">Rol</th>', '<th>Tipo</th>', '<th>Uso en el TFI</th>',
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
        self.client.get('/modulo-1/')  # consume the success message
        casos = [
            ({'X': 'nivel'}, 'La columna «nivel» no está en tu tabla de trabajo.'),
            ({'X': 'no_existe'}, 'La columna «no_existe» no está en tu tabla de trabajo.'),
            ({}, 'Elegí al menos una columna para algún rol.'),
        ]
        for roles, mensaje in casos:
            r = self._asignar(**roles)
            self.assertEqual(r.status_code, 302)
            html = self.client.get('/modulo-1/').content.decode()
            self.assertIn(mensaje, html)
            self.assertNotIn('Roles asignados.', html)
            card = self._card_roles(html)
            self.assertIn('<td>monto</td>', card)
            self.assertEqual(card.count('Sin asignar'), 5)

    def test_asignar_roles_sin_tabla_de_trabajo_es_error(self):
        r = self._asignar(X='monto')
        self.assertEqual(r.status_code, 302)
        html = self.client.get('/modulo-1/').content.decode()
        self.assertIn('Primero armá tu tabla de trabajo.', html)
        self.assertNotIn('id="cardRolesAsignados"', html)
        self._armar_tabla_trabajo()
        html = self.client.get('/modulo-1/').content.decode()
        self.assertIn('id="btnAsignarRoles"', html)
        self.assertNotIn('id="cardRolesAsignados"', html)

    def test_eliminar_roles_no_borra_archivo_ni_tabla(self):
        self._armar_tabla_trabajo()
        self._asignar(X='monto', U='sucursal')
        r = self.client.post('/modulo-1/roles/eliminar/')
        self.assertEqual(r.status_code, 302)
        self.assertEqual(r['Location'], '/modulo-1/')
        html = self.client.get('/modulo-1/').content.decode()
        self.assertIn('Roles eliminados.', html)
        self.assertNotIn('id="cardRolesAsignados"', html)
        self.assertIn('id="btnAsignarRoles"', html)
        self.assertIn('id="tablaTrabajo"', html)
        self.assertTrue(os.path.exists(os.path.join(self.ds_dir, 'ventas.csv')))
        self.assertNotIn('selected', self._modal_roles(html))
        self.assertEqual(self.client.get('/modulo-1/roles/').status_code, 405)
        self.assertEqual(self.client.get('/modulo-1/roles/eliminar/').status_code, 405)

    def test_rol_con_columna_quitada_de_la_tabla_queda_sin_asignar(self):
        self._armar_tabla_trabajo()
        self._asignar(X='monto', G='tipo')
        self._armar_tabla_trabajo(columnas=('tipo', 'fraude', 'sucursal'))
        html = self.client.get('/modulo-1/').content.decode()
        card = self._card_roles(html)
        self.assertIn('<td>tipo</td>', card)
        self.assertNotIn('monto', card)
        self.assertEqual(card.count('Sin asignar'), 5)
        modal = self._modal_roles(html)
        self.assertNotIn('value="monto"', modal)
        self.assertEqual(modal.count(' selected'), 1)

    def test_modal_roles_es_opcional_y_explica_que_columna_elegir(self):
        self._armar_tabla_trabajo()
        modal = self._modal_roles(self.client.get('/modulo-1/').content.decode())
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
        modal = self._modal_roles(self.client.get('/modulo-1/').content.decode())
        for col in ['monto', 'tipo', 'fraude', 'sucursal']:
            self.assertEqual(modal.count(f'<option value="{col}">{col}</option>'), 6)
        for etiqueta in ['— texto', '— número', ' valores<', ' valor<']:
            self.assertNotIn(etiqueta, modal)
        self._asignar(X='monto')
        modal = self._modal_roles(self.client.get('/modulo-1/').content.decode())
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
        modal = self._modal_roles(self.client.get('/modulo-1/').content.decode())
        for rol, tipo, uso in self.ROLES_TFI:
            self.assertIn(f'<span class="badge bg-primary me-1">{rol}</span> <strong>{tipo}</strong>', modal)
            self.assertIn(f'Uso en el TFI:</span> {uso}', modal)
        # the plain-language expansion stays
        for texto in ['Número continuo (puede tener decimales).', 'Elegí una columna numérica entera',
                      'entre 2 % y 50 %', 'Ej.: cliente, sucursal, partido, servidor.']:
            self.assertIn(texto, modal)
        self._asignar(X='monto')
        card = self._card_roles(self.client.get('/modulo-1/').content.decode())
        for rol, tipo, uso in self.ROLES_TFI:
            self.assertIn(f'<td><strong>{rol}</strong></td>', card)
            self.assertIn(f'<td class="small">{tipo}</td>', card)
            self.assertIn(f'<td class="small">{uso}</td>', card)

    def test_una_columna_puede_cumplir_varios_roles(self):
        self._armar_tabla_trabajo()
        r = self._asignar(X='monto', W='monto')
        self.assertEqual(r.status_code, 302)
        html = self.client.get('/modulo-1/').content.decode()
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
        self.assertIn('>Dimensiones</button>', activa)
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
        trabajo = html[html.index('id="cardTablaTrabajo"'):html.index('<!-- Roles sobre la tabla de trabajo -->')]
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

    def test_seccion_de_preparacion_visible_con_las_siete_consignas(self):
        html = self.client.get('/modulo-1/').content.decode()
        self.assertNotIn('d-none', html[html.index('id="seccionPreparacion"'):][:80])
        seccion = html[html.index('id="seccionPreparacion"'):]
        self.assertIn('7. Guardado', seccion)
        self.assertNotIn('<select class="form-select form-select-sm" name="rol_X"', seccion)

    def test_modulo_sin_archivos_muestra_carga(self):
        os.remove(os.path.join(self.ds_dir, 'ventas.csv'))
        r = self.client.get('/modulo-1/')
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, 'name="archivo_csv"')
