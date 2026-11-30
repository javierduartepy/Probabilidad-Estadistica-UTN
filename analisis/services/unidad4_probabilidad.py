"""4. Probabilidad y Teorema de Bayes over the work table of 1. Preparación (the same one modules 2 and 3 use).

The experiment is the one of 3. Conteo y Probabilidad: choosing one row of the work table at random. The event B
("éxito": column == value) is the same one module 3 uses: it is read from and written to module 3's state with
its helpers (validar_parte, parte_vigente, guardar_b), so A is never touched here. The partition E₁ … Eₖ is the
set of categories of one categorical column (rows without data in it are excluded and counted), in the scale
order the user types (empty = alphabetical or numeric). Sections:
- Partición y árbol: checks of the partition, priors P(Eᵢ), likelihoods P(B | Eᵢ), leaves and the tree chart.
- Probabilidad total: P(B) = Σ P(B | Eᵢ) · P(Eᵢ) term by term, compared with P(B) counted directly.
- Teorema de Bayes: posteriors P(Eᵢ | B) with bayes(), checked against pd.crosstab(normalize='columns').
Every check raises ValueError with a Spanish message shown to the user.
"""
import json
import math

import numpy as np
import pandas as pd

from . import graficos
from . import unidad3_probabilidad as prob

AVISO_DEFINICION = 'Definí el evento B y la partición en «4. Probabilidad y Teorema de Bayes» para calcular.'
SUBINDICES = '₀₁₂₃₄₅₆₇₈₉'

# Result sections in page and report order ('grafico': text of its chart button, None: no chart)
SECCIONES = [
    {'accion': 'particion', 'pagina': 'particion', 'id': 'Particion',
     'titulo': 'Partición, probabilidades a priori y verosimilitudes', 'boton': 'Calcular',
     'grafico': 'Diagrama de árbol',
     'texto': 'Cada fila con dato en la columna de partición pertenece a una sola categoría Eᵢ. Se verifica con '
              'conjuntos de índices que las categorías son mutuamente excluyentes y exhaustivas, y se calculan '
              'P(Eᵢ) = filas de Eᵢ / N, P(B | Eᵢ) = filas de Eᵢ con B / filas de Eᵢ y la probabilidad de cada '
              'camino del árbol.'},
    {'accion': 'total', 'pagina': 'bayes', 'id': 'ProbabilidadTotal',
     'titulo': 'Probabilidad total', 'boton': 'Calcular', 'grafico': None,
     'texto': 'P(B) = Σ P(B | Eᵢ) · P(Eᵢ), término a término, comparada con P(B) contada directamente sobre las '
              'mismas filas.'},
    {'accion': 'bayes', 'pagina': 'bayes', 'id': 'Bayes',
     'titulo': 'Teorema de Bayes', 'boton': 'Calcular', 'grafico': 'Gráfico a priori y a posteriori',
     'texto': 'P(Eᵢ | B) = P(Eᵢ) · P(B | Eᵢ) / P(B): qué parte de los casos de B aporta cada categoría. Se '
              'verifica con pd.crosstab(..., normalize=\'columns\').'},
]
SECCION = {s['accion']: s for s in SECCIONES}
PAGINA_DE_ACCION = {s['accion']: s['pagina'] for s in SECCIONES}
_prob = prob._prob


def _sub(i):
    return ''.join(SUBINDICES[int(d)] for d in str(i))


def _nombres(categorias):
    textos = [f'«{c}»' for c in categorias]
    return textos[0] if len(textos) == 1 else ', '.join(textos[:-1]) + ' y ' + textos[-1]


# --- Bayes ---

def bayes(priori, verosimilitud):
    """Posteriors P(Eᵢ | B) = P(Eᵢ) · P(B | Eᵢ) / Σ P(Eⱼ) · P(B | Eⱼ). Lists give a list; a Series of priors
    gives a Series with its index (values are matched by position)."""
    p = np.asarray(priori, dtype=float)
    v = np.asarray(verosimilitud, dtype=float)
    if p.shape != v.shape:
        raise ValueError('Las probabilidades a priori y las verosimilitudes deben tener la misma cantidad de '
                         f'valores ({p.size} y {v.size}).')
    if p.size == 0:
        raise ValueError('Se necesita al menos una categoría.')
    if ((p < 0) | (p > 1) | (v < 0) | (v > 1)).any():
        raise ValueError('Cada probabilidad debe estar entre 0 y 1.')
    conjunta = p * v
    total = conjunta.sum()
    if total == 0:
        raise ValueError('La probabilidad total P(B) es 0: B no ocurre en ninguna categoría, no se puede aplicar el '
                         'teorema de Bayes.')
    posteriori = conjunta / total
    if isinstance(priori, pd.Series):
        return pd.Series(posteriori, index=priori.index)
    return posteriori.tolist()


# --- State and the shared definition ---

def estado_vacio():
    return {'particion': None, 'pedidos': []}


def normalizar(estado):
    """A saved state with every key (sessions saved before a key existed)."""
    return {**estado_vacio(), **(estado or {})}


def validar_particion(df, tipos, datos, b_columna=None):
    """{'columna', 'orden'}: a categorical column of the work table other than B's, in the typed order."""
    columna = (datos.get('particion') or '').strip()
    if not columna:
        raise ValueError('Elegí la columna de la partición.')
    if columna == b_columna:
        raise ValueError('Elegí para la partición una columna distinta de la del evento B.')
    orden = datos.get('orden')
    if isinstance(orden, list):
        orden = json.dumps(orden, ensure_ascii=False)
    return {'columna': columna, 'orden': prob.orden_escala(df, tipos, columna, orden or '', 'una partición')}


def vigente(estado3, estado4, df, tipos):
    """(B, partition): each one if it is saved and still fits the current work table, else None."""
    b = prob.parte_vigente(estado3, df, tipos, 'b')
    guardada = estado4.get('particion')
    particion = None
    if guardada:
        try:
            particion = validar_particion(df, tipos, {'particion': guardada.get('columna'),
                                                      'orden': guardada.get('orden')}, b and b['b_columna'])
        except ValueError:
            particion = None
    return b, particion


def definir(estado3, estado4, df, tipos, datos):
    """Validate B and the partition together; only when both are valid save B in module 3's state (A kept)
    and the partition in this module's state."""
    b = prob.validar_parte(df, tipos, datos, 'b')
    particion = validar_particion(df, tipos, datos, b['b_columna'])
    prob.guardar_b(estado3, df, tipos, datos)
    estado4['particion'] = particion


def contexto_definicion(estado3, estado4, df, tipos):
    """The definition card: selectors (columns with few categories), current choice and its description."""
    columnas = prob.columnas_evento(df, tipos)
    valores = {c: prob.categorias(df[c]) for c in columnas}
    b, particion = vigente(estado3, estado4, df, tipos)
    b_columna = b['b_columna'] if b else (columnas[0] if columnas else '')
    if particion:
        p_columna = particion['columna']
    else:
        p_columna = next((c for c in columnas if c != b_columna), columnas[0] if columnas else '')
    if b and particion:
        falta = ''
    elif b:
        falta = 'Todavía falta definir la partición.'
    elif particion:
        falta = 'Todavía falta definir el evento B.'
    else:
        falta = 'Todavía falta definir el evento B y la partición.'
    return {'def_columnas': columnas, 'def_categorias': valores, 'def_falta': falta,
            'def_b_texto': prob.describir_parte(b, 'b') if b else '',
            'def_particion_texto': (f'Partición: «{particion["columna"]}» en el orden '
                                    f'{" < ".join(particion["orden"])} (k = {len(particion["orden"])} categorías)'
                                    if particion else ''),
            'def_sel': {'b_columna': b_columna, 'b_valores': valores.get(b_columna, []),
                        'b_valor': b['b_valor'] if b else '', 'particion': p_columna,
                        'orden': ', '.join(particion['orden']) if particion else ''}}


# --- Calculations ---

def _base(df, b, particion):
    """Partition labels of the rows with data, B marked on those rows, priors, likelihoods and counts."""
    columna, orden = particion['columna'], particion['orden']
    grupos = prob.etiquetas(df[columna])[0]
    texto_b = prob.etiquetas(df[b['b_columna']])[0].reindex(grupos.index)
    es_b = texto_b.eq(b['b_valor'])
    n = len(grupos)
    conteo = grupos.value_counts().reindex(orden, fill_value=0)
    con_b = es_b.groupby(grupos).sum().reindex(orden, fill_value=0)
    priori = conteo / n
    verosimilitud = (con_b / conteo).fillna(0.0)
    return {'columna': columna, 'orden': orden, 'grupos': grupos, 'es_b': es_b, 'n': n,
            'excluidas': len(df) - n, 'conteo': conteo, 'con_b': con_b, 'priori': priori,
            'verosimilitud': verosimilitud}


def calcular_particion(df, b, particion):
    d = _base(df, b, particion)
    columna, orden, n, k = d['columna'], d['orden'], d['n'], len(d['orden'])
    if n == 0:
        raise ValueError(f'«{columna}» no tiene filas con dato.')
    # each category as a set of row indices: pairwise disjoint and together every considered row
    conjuntos = {c: set(d['grupos'].index[d['grupos'] == c]) for c in orden}
    vacias = all(not (conjuntos[orden[i]] & conjuntos[orden[j]]) for i in range(k) for j in range(i + 1, k))
    union = set().union(*conjuntos.values())
    exhaustivas = union == set(d['grupos'].index)
    priori, veros = d['priori'], d['verosimilitud']
    filas = [[c, int(d['conteo'][c]), _prob(priori[c]), int(d['con_b'][c]), _prob(veros[c]), _prob(1 - veros[c])]
             for c in orden]
    hojas = []
    for c in orden:
        hojas.append([f'{c} → B', _prob(priori[c] * veros[c])])
        hojas.append([f'{c} → Bᶜ', _prob(priori[c] * (1 - veros[c]))])
    suma = float((priori * veros).sum() + (priori * (1 - veros)).sum())
    ramas = [(c, float(priori[c]), [('B', float(veros[c]), float(priori[c] * veros[c])),
                                     ('Bᶜ', float(1 - veros[c]), float(priori[c] * (1 - veros[c])))])
             for c in orden]
    verifica = lambda ok: 'se verifica' if ok else 'no se verifica'  # noqa: E731
    return {'titulo': f'Partición por «{columna}» (k = {k} categorías)', 'bloques': [
        prob._bloque('', [f'Filas consideradas: N = {n} (con dato en «{columna}») · filas sin dato en «{columna}»: '
                          f'{d["excluidas"]} (excluidas)']),
        prob._bloque('Verificación de la partición', [
            f'Mutuamente excluyentes: las {k * (k - 1) // 2} intersecciones Eᵢ ∩ Eⱼ (i ≠ j) están vacías → '
            f'{verifica(vacias)}',
            f'Colectivamente exhaustivas: E₁ ∪ … ∪ E{_sub(k)} reúne las {len(union)} filas consideradas → '
            f'{verifica(exhaustivas)}',
            f'Σ P(Eᵢ) = {_prob(float(priori.sum()))}']),
        prob._bloque('Probabilidades a priori y verosimilitudes', [],
                     prob._tabla([columna, 'Filas', 'P(Eᵢ)', 'Filas con B', 'P(B | Eᵢ)', 'P(Bᶜ | Eᵢ)'], filas)),
        prob._bloque('Hojas del árbol (probabilidad de cada camino)',
                     [f'Suma de las {2 * k} hojas = {_prob(suma)} → {verifica(math.isclose(suma, 1))}'],
                     prob._tabla(['Camino', 'P(Eᵢ) · P(B | Eᵢ) o P(Eᵢ) · P(Bᶜ | Eᵢ)'], hojas))],
        'dibujar': lambda: graficos.arbol('Ω', ramas, f'Árbol de probabilidades: partición por {columna} y B',
                                          ('P(Eᵢ)', 'P(B | Eᵢ) · P(Bᶜ | Eᵢ)', 'P(camino)'))}


def calcular_total(df, b, particion):
    d = _base(df, b, particion)
    columna, orden, n = d['columna'], d['orden'], d['n']
    if n == 0:
        raise ValueError(f'«{columna}» no tiene filas con dato.')
    priori, veros = d['priori'], d['verosimilitud']
    terminos = veros * priori
    total = float(terminos.sum())
    nb = int(d['es_b'].sum())
    directa = nb / n
    filas = [[c, _prob(veros[c]), _prob(priori[c]), _prob(terminos[c])] for c in orden]
    filas.append(['Total', prob.SIN_VALOR, _prob(float(priori.sum())), _prob(total)])
    suma = ' + '.join(f'{_prob(veros[c])} · {_prob(priori[c])}' for c in orden)
    if math.isclose(total, directa, abs_tol=1e-12):
        comparacion = (f'Probabilidad total = {_prob(total)} · P(B) directa = {_prob(directa)} → coinciden: son '
                       f'iguales salvo redondeo de punto flotante (diferencia {abs(total - directa):.2g}).')
    else:
        comparacion = (f'Probabilidad total = {_prob(total)} · P(B) directa = {_prob(directa)} → no coinciden '
                       f'(diferencia {abs(total - directa):.4f}).')
    return {'titulo': f'P(B) con la partición por «{columna}»', 'bloques': [
        prob._bloque('', [f'{prob.describir_parte(b, "b")} · N = {n} filas con dato en «{columna}»'],
                     prob._tabla(['Categoría', 'P(B | Eᵢ)', 'P(Eᵢ)', 'P(B | Eᵢ) · P(Eᵢ)'], filas)),
        prob._bloque('Término a término', [f'P(B) = {suma} = {_prob(total)}']),
        prob._bloque('Comparación con el cálculo directo', [f'P(B) directa = {nb} / {n} = {_prob(directa)}',
                                                             comparacion])]}


def calcular_bayes(df, b, particion):
    d = _base(df, b, particion)
    columna, orden = d['columna'], d['orden']
    priori, veros = d['priori'], d['verosimilitud']
    if d['n'] == 0:
        raise ValueError(f'«{columna}» no tiene filas con dato.')
    posteriori = bayes(priori, veros)
    conjunta = priori * veros
    total = float(conjunta.sum())
    marca = d['es_b'].map({True: 'B', False: 'Bᶜ'})
    cruzada = pd.crosstab(d['grupos'], marca, normalize='columns')['B'].reindex(orden, fill_value=0)
    coincide = np.allclose(cruzada.to_numpy(), posteriori.to_numpy())
    filas = [[c, _prob(priori[c]), _prob(veros[c]), _prob(conjunta[c]), _prob(posteriori[c])] for c in orden]
    filas.append(['Total', _prob(float(priori.sum())), prob.SIN_VALOR, _prob(total),
                  _prob(float(posteriori.sum()))])
    mayor_v = [c for c in orden if math.isclose(veros[c], veros.max())]
    mayor_p = [c for c in orden if math.isclose(posteriori[c], posteriori.max())]
    if set(mayor_v) == set(mayor_p):
        respuesta = ('Sí: la categoría con mayor proporción de B es también la que aporta más casos de B '
                     '(su P(Eᵢ | B) es la más alta).')
    elif set(mayor_v) & set(mayor_p):
        respuesta = ('En parte: hay empate en el máximo y las categorías con mayor proporción de B no son '
                     'exactamente las que aportan más casos de B, porque P(Eᵢ | B) también depende del peso de '
                     'cada categoría en la población, P(Eᵢ).')
    else:
        respuesta = ('No: la categoría con mayor proporción de B no coincide con la que aporta más casos de B, '
                     'porque P(Eᵢ | B) también depende del peso de cada categoría en la población, P(Eᵢ).')
    return {'titulo': f'P(Eᵢ | B) con la partición por «{columna}»', 'bloques': [
        prob._bloque('', [], prob._tabla(['Categoría', 'P(Eᵢ)', 'P(B | Eᵢ)', 'P(Eᵢ) · P(B | Eᵢ)', 'P(Eᵢ | B)'],
                                         filas)),
        prob._bloque('Verificación', [
            f'P(Eᵢ | B) = P(Eᵢ) · P(B | Eᵢ) / P(B), con P(B) = {_prob(total)}',
            "pd.crosstab(Eᵢ, B, normalize='columns'): la columna B coincide con P(Eᵢ | B) → "
            + ('se verifica' if coincide else 'no se verifica')]),
        prob._bloque('Lectura', [
            f'Mayor P(B | Eᵢ): {_nombres(mayor_v)} ({_prob(float(veros.max()))})',
            f'Mayor P(Eᵢ | B): {_nombres(mayor_p)} ({_prob(float(posteriori.max()))})',
            respuesta,
            'Papel de la probabilidad a priori: P(Eᵢ | B) es proporcional a P(Eᵢ) · P(B | Eᵢ). Una categoría con '
            'una proporción de B moderada pero mucho peso en la población puede aportar más casos de B que otra '
            'con una proporción mayor y poco peso.'])],
        'dibujar': lambda: graficos.barras_agrupadas(
            orden, {'A priori P(Eᵢ)': priori.tolist(), 'A posteriori P(Eᵢ | B)': posteriori.tolist()},
            f'Probabilidad a priori y a posteriori según {columna}', 'Probabilidad')}


CALCULOS = {'particion': calcular_particion, 'total': calcular_total, 'bayes': calcular_bayes}


# --- Saved requests ---

def _buscar(estado4, accion):
    return next((p for p in estado4['pedidos'] if p['accion'] == accion), None)


def registrar(estado3, estado4, df, tipos, datos):
    """Validate one request (any dict-like: the POST) and apply it to the saved states; ValueError otherwise."""
    accion = datos.get('accion', '')
    if accion == 'definir':
        definir(estado3, estado4, df, tipos, datos)
    elif accion in CALCULOS:
        b, particion = vigente(estado3, estado4, df, tipos)
        if b is None or particion is None:
            raise ValueError(AVISO_DEFINICION)
        CALCULOS[accion](df, b, particion)
        if _buscar(estado4, accion) is None:
            estado4['pedidos'].append({'accion': accion, 'grafico': False})
    elif accion in ('quitar', 'grafico'):
        objetivo = datos.get('objetivo', '')
        pedido = _buscar(estado4, objetivo)
        if pedido is None:
            raise ValueError('No hay un resultado para limpiar.' if accion == 'quitar'
                             else 'Primero calculá el resultado.')
        if accion == 'quitar':
            estado4['pedidos'].remove(pedido)
        elif not SECCION[objetivo]['grafico']:
            raise ValueError('Este resultado no tiene gráfico.')
        else:
            pedido['grafico'] = True
    else:
        raise ValueError('Acción desconocida.')


def seccion_de(datos):
    """Section where a request's error is shown ('definicion' for the definition card)."""
    accion = datos.get('accion', '')
    if accion == 'definir':
        return 'definicion'
    return datos.get('objetivo', '') if accion in ('quitar', 'grafico') else accion


def resultados(estado3, estado4, df, tipos, pagina=None):
    """{action: [card]} recalculated on the current table; a requested chart is drawn; requests that no longer
    fit (definition missing, B never occurs) are skipped."""
    b, particion = vigente(estado3, estado4, df, tipos)
    if b is None or particion is None:
        return {}
    tarjetas = {}
    for p in estado4.get('pedidos', []):
        if p['accion'] not in CALCULOS or (pagina and PAGINA_DE_ACCION[p['accion']] != pagina):
            continue
        try:
            datos = CALCULOS[p['accion']](df, b, particion)
        except ValueError:
            continue
        dibujar = datos.pop('dibujar', None)
        datos.update(p, imagen=dibujar() if p['grafico'] and dibujar else None)
        tarjetas.setdefault(p['accion'], []).append(datos)
    return tarjetas


def secciones(pagina, estado3, estado4, df, tipos, error=None):
    """Sections of a submenu page with their cards and messages."""
    b, particion = vigente(estado3, estado4, df, tipos)
    tarjetas = resultados(estado3, estado4, df, tipos, pagina)
    return [{**s, 'aviso': AVISO_DEFINICION if b is None or particion is None else '',
             'tarjetas': tarjetas.get(s['accion'], []),
             'error': error['texto'] if error and error['seccion'] == s['accion'] else ''}
            for s in SECCIONES if s['pagina'] == pagina]


def informe(estado3, estado4, df, tipos):
    """Every section with results (both pages), in page order, with the requested charts."""
    tarjetas = resultados(estado3, estado4, df, tipos)
    return [{**s, 'tarjetas': tarjetas[s['accion']]} for s in SECCIONES if tarjetas.get(s['accion'])]
