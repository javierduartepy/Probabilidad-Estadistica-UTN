"""Chart layout: many or long category names are drawn on a horizontal chart so they never overlap."""
from django.test import SimpleTestCase

from analisis.services import graficos

MINISTERIOS = ['Jefatura de Gabinete de Ministros', 'Ministerio de Salud', 'Ministerio de Cultura',
               'Procuración General de la Ciudad de Buenos Aires', 'Ministerio de Educación', 'Ministerio de Hacienda',
               'Ministerio de Justicia y Seguridad', 'Secretaría General y Relaciones Internacionales']


class DisposicionTests(SimpleTestCase):

    def test_pocas_categorias_cortas_van_verticales(self):
        self.assertEqual(graficos.disposicion(['F', 'M']), ('vertical', 3.6))

    def test_muchas_o_largas_van_horizontales_y_crecen_en_alto(self):
        orientacion, alto = graficos.disposicion(MINISTERIOS)
        self.assertEqual(orientacion, 'horizontal')
        self.assertEqual(alto, max(3.6, 0.42 * len(MINISTERIOS) + 1.2))
        self.assertEqual(graficos.disposicion(['A', 'B', 'C', 'D', 'E', 'F', 'G'])[0], 'horizontal')
        self.assertEqual(graficos.disposicion(['Ministerio de Salud', 'Otro'])[0], 'horizontal')

    def test_nombres_largos_se_cortan(self):
        self.assertEqual(graficos.etiqueta('Ministerio de Salud'), 'Ministerio de Salud')
        largo = 'Procuración General de la Ciudad de Buenos Aires'
        self.assertEqual(graficos.etiqueta(largo), largo[:graficos.MAX_ETIQUETA - 1] + '…')

    def test_todos_los_graficos_de_categorias_se_dibujan_con_nombres_largos(self):
        n = len(MINISTERIOS)
        for uri in (graficos.barras(MINISTERIOS, list(range(n)), 't'),
                    graficos.cajas([[1, 2, 3]] * n, MINISTERIOS, 't', 'edad'),
                    graficos.barras_agrupadas(MINISTERIOS, {'F': list(range(n)), 'M': list(range(n))}, 't', '%')):
            self.assertTrue(uri.startswith('data:image/png;base64,'))


class ArbolTests(SimpleTestCase):

    def _ramas(self, nombres):
        p = 1 / len(nombres)
        return [(c, p, [('B', 0.25, p * 0.25), ('Bᶜ', 0.75, p * 0.75)]) for c in nombres]

    def test_arbol_crece_en_alto_con_las_hojas(self):
        self.assertEqual(graficos.alto_arbol(4), 3.6)
        self.assertEqual(graficos.alto_arbol(40), 0.36 * 40 + 1.2)
        self.assertGreater(graficos.alto_arbol(2 * len(MINISTERIOS)), graficos.alto_arbol(4))

    def test_arbol_con_muchas_ramas_y_nombres_largos(self):
        for nombres in (['F', 'M'], MINISTERIOS):
            uri = graficos.arbol('Ω', self._ramas(nombres), 'Árbol', ('P(Eᵢ)', 'P(· | Eᵢ)', 'P(camino)'))
            self.assertTrue(uri.startswith('data:image/png;base64,'))


class DiscretasTests(SimpleTestCase):
    """Probability functions of discrete variables: stems, step distribution function and comparisons."""

    def test_marcas_del_eje_se_espacian_con_muchos_valores(self):
        # close numeric values never get overlapping labels: at least a tenth of the range between labels,
        # first and last value always labelled
        self.assertEqual(graficos.marcas_separadas([4, 20, 22, 35, 39, 44, 52, 66, 79, 86, 88, 111, 199, 239]),
                         [4, 35, 66, 111, 199, 239])
        self.assertEqual(graficos.marcas_separadas([0, 1, 2, 3]), [0, 1, 2, 3])
        self.assertEqual(graficos.marcas_separadas([0, 10, 99, 100]), [0, 10, 100])
        self.assertEqual(graficos.marcas_separadas([7]), [7])
        self.assertEqual(graficos.paso_marcas(11), 1)
        self.assertEqual(graficos.paso_marcas(20), 1)
        self.assertEqual(graficos.paso_marcas(101), 6)

    def test_bastones_y_funcion_de_distribucion(self):
        for valores in ([0, 1, 2], list(range(101))):
            p = [1 / len(valores)] * len(valores)
            acumuladas = [(i + 1) / len(valores) for i in range(len(valores))]
            for uri in (graficos.bastones(valores, p, 't', 'k'),
                        graficos.bastones_y_acumulada(valores, p, acumuladas, 't', 'y')):
                self.assertTrue(uri.startswith('data:image/png;base64,'))

    def test_comparar_funciones_de_probabilidad(self):
        for etiquetas in (['0', '1', '2', '3 o más'], [str(k) for k in range(101)]):
            n = len(etiquetas)
            uri = graficos.comparar_probabilidades(etiquetas, {'Empírica': [1 / n] * n, 'Modelo': [1 / n] * n},
                                                   't', 'y')
            self.assertTrue(uri.startswith('data:image/png;base64,'))
