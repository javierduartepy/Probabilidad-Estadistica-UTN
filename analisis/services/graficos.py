"""Charts drawn with matplotlib (Agg) and returned as PNG data URIs, so the same image shows in a page and
prints in an exported report without JavaScript. Every chart uses the system palette and font family."""
import base64
import io
import math

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

AZUL, NOCHE, GRIS = '#0d6efd', '#0f172a', '#94a3b8'
plt.rcParams.update({
    'font.family': ['DejaVu Sans', 'sans-serif'],
    'axes.edgecolor': GRIS, 'axes.labelcolor': NOCHE, 'xtick.color': NOCHE, 'ytick.color': NOCHE,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold',
})


MAX_ETIQUETA = 40     # longer category names are cut with '…'
MAX_VERTICAL = 6      # more categories than this go on a horizontal chart
MAX_LARGO_VERTICAL = 12  # a name longer than this also goes horizontal (names never overlap)


def disposicion(etiquetas):
    """('vertical' | 'horizontal', figure height): many or long category names are drawn on the vertical axis
    of a horizontal chart, one row each, so the figure grows with the number of categories."""
    textos = [str(e) for e in etiquetas]
    if len(textos) <= MAX_VERTICAL and all(len(t) <= MAX_LARGO_VERTICAL for t in textos):
        return 'vertical', 3.6
    return 'horizontal', max(3.6, 0.42 * len(textos) + 1.2)


def etiqueta(texto):
    texto = str(texto)
    return texto if len(texto) <= MAX_ETIQUETA else texto[:MAX_ETIQUETA - 1] + '…'


def _figura(etiquetas):
    orientacion, alto = disposicion(etiquetas)
    fig, ax = plt.subplots(figsize=(7.5 if orientacion == 'horizontal' else 7, alto))
    return fig, ax, orientacion == 'horizontal', [etiqueta(e) for e in etiquetas]


def _ejes(ax, horizontal, titulo, eje_valor):
    """Title and value-axis label; on a horizontal chart the first category stays on top."""
    ax.set_title(titulo)
    if horizontal:
        ax.set_xlabel(eje_valor)
        ax.invert_yaxis()
    else:
        ax.set_ylabel(eje_valor)


def _a_uri(fig):
    buffer = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buffer, format='png', dpi=150)
    plt.close(fig)
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


def barras(etiquetas, valores, titulo, eje_y='Frecuencia'):
    """Bar chart (frequency tables). 'etiquetas' are shown as text in the given order."""
    fig, ax, horizontal, nombres = _figura(etiquetas)
    posiciones = range(len(nombres))
    (ax.barh if horizontal else ax.bar)(posiciones, valores, color=AZUL)
    (ax.set_yticks if horizontal else ax.set_xticks)(list(posiciones), nombres)
    _ejes(ax, horizontal, titulo, eje_y)
    return _a_uri(fig)


def barras_agrupadas(etiquetas, series, titulo, eje_valor):
    """Grouped bars: one group per category in 'etiquetas', one bar per entry of 'series' ({name: values})."""
    fig, ax, horizontal, nombres = _figura(etiquetas)
    ancho = 0.8 / len(series)
    colores = plt.cm.Blues([0.45 + 0.5 * i / max(len(series) - 1, 1) for i in range(len(series))])
    for i, (nombre, valores) in enumerate(series.items()):
        posiciones = [j + i * ancho for j in range(len(nombres))]
        (ax.barh if horizontal else ax.bar)(posiciones, valores, ancho, label=etiqueta(nombre), color=colores[i])
    centros = [j + ancho * (len(series) - 1) / 2 for j in range(len(nombres))]
    (ax.set_yticks if horizontal else ax.set_xticks)(centros, nombres)
    _ejes(ax, horizontal, titulo, eje_valor)
    ax.legend(frameon=False)
    return _a_uri(fig)


def histograma(valores, limites, titulo, eje_x):
    """Histogram with the given class limits (e.g. the Sturges classes of a grouped table)."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(valores, bins=limites, color=AZUL, edgecolor='white')
    ax.set_title(titulo)
    ax.set_xlabel(eje_x)
    ax.set_ylabel('Frecuencia')
    return _a_uri(fig)


def cajas(series, etiquetas, titulo, eje_y):
    """Box plot: one box per series (one series = a single box plot; several = comparative by group)."""
    fig, ax, horizontal, nombres = _figura(etiquetas)
    ax.boxplot(series, labels=nombres, vert=not horizontal, patch_artist=True,
               boxprops={'facecolor': '#dbeafe', 'edgecolor': AZUL}, medianprops={'color': NOCHE},
               whiskerprops={'color': AZUL}, capprops={'color': AZUL},
               flierprops={'marker': 'o', 'markerfacecolor': GRIS, 'markeredgecolor': GRIS, 'markersize': 3})
    _ejes(ax, horizontal, titulo, eje_y)
    return _a_uri(fig)


def alto_arbol(hojas):
    """Height of a probability tree: one row per leaf, so many branches never overlap."""
    return max(3.6, 0.36 * hojas + 1.2)


def arbol(raiz, ramas, titulo, encabezados=('Rama', 'Condicional', 'Camino')):
    """Two-level probability tree drawn left to right. 'ramas': [(name, p, [(leaf, conditional p, path p), ...])].
    Each leaf is one row (the figure grows with them), names are cut with 'etiqueta' and drawn in their own
    column, every branch carries its probability and the leaves end with the path probability and their sum."""
    hojas = sum(len(h) for _n, _p, h in ramas)
    fig, ax = plt.subplots(figsize=(10, alto_arbol(hojas)))
    tam = 8 if hojas > 12 else 9
    caja = {'facecolor': 'white', 'edgecolor': 'none', 'pad': 0.5}
    fila, y_ramas, total = hojas - 1, [], 0.0
    for nombre, p, sub in ramas:
        ys = [fila - j for j in range(len(sub))]
        fila -= len(sub)
        y_rama = sum(ys) / len(ys) if ys else fila
        y_ramas.append((nombre, p, y_rama))
        ax.plot([3.4] * 2, [y_rama, y_rama], 'o', color=AZUL, markersize=3)
        for (hoja, condicional, camino), y in zip(sub, ys):
            ax.plot([3.4, 4.4], [y_rama, y], color=AZUL, linewidth=1)
            ax.text(3.9, (y_rama + y) / 2, f'{condicional:.4f}', fontsize=tam - 1, ha='center', va='center',
                    color=NOCHE, bbox=caja)
            ax.text(4.5, y, etiqueta(hoja), fontsize=tam, va='center', color=NOCHE)
            ax.text(5.4, y, f'{camino:.4f}', fontsize=tam, va='center', color=NOCHE, fontweight='bold')
            total += camino
    y_raiz = sum(y for _n, _p, y in y_ramas) / len(y_ramas) if y_ramas else 0
    ax.text(-0.05, y_raiz, etiqueta(raiz), fontsize=tam + 1, ha='right', va='center', color=NOCHE, fontweight='bold')
    for nombre, p, y in y_ramas:
        ax.plot([0, 1.1], [y_raiz, y], color=AZUL, linewidth=1)
        # near the branch end, where branches are furthest apart (labels never overlap with many branches)
        ax.text(0.88, y_raiz + 0.8 * (y - y_raiz), f'{p:.4f}', fontsize=tam - 1, ha='center', va='center',
                color=NOCHE, bbox=caja)
        ax.text(1.15, y, etiqueta(nombre), fontsize=tam, va='center', color=NOCHE)
        ax.plot([1.12, 3.4], [y, y], color=GRIS, linewidth=0.6, linestyle=':', zorder=0)
    arriba = hojas - 0.2
    for x, texto in zip((0.88, 3.9, 5.4), encabezados):
        ax.text(x, arriba, texto, fontsize=tam, ha='center' if x < 5 else 'left', color=GRIS, fontweight='bold')
    ax.text(5.4, -1, f'Suma = {total:.4f}', fontsize=tam, va='center', color=NOCHE, fontweight='bold')
    ax.set_xlim(-0.6, 6.4)
    ax.set_ylim(-1.5, hojas + 0.3)
    ax.axis('off')
    ax.set_title(titulo)
    return _a_uri(fig)


MAX_MARCAS = 20  # more values than this on a discrete axis: only every few are labelled


def paso_marcas(cantidad):
    """Step between labelled values on a discrete axis, so at most MAX_MARCAS labels are drawn."""
    return max(1, math.ceil(cantidad / MAX_MARCAS))


def marcas_separadas(valores, divisiones=10):
    """Values of a numeric axis that get a label: at least range/divisiones apart so close values never
    overlap; the first and last value are always labelled (the last replaces a too-close previous one)."""
    valores = sorted(valores)
    if len(valores) < 2:
        return list(valores)
    separacion = (valores[-1] - valores[0]) / divisiones
    elegidos = [valores[0]]
    for v in valores[1:]:
        if v - elegidos[-1] >= separacion:
            elegidos.append(v)
    if elegidos[-1] != valores[-1]:
        if len(elegidos) > 1 and valores[-1] - elegidos[-1] < separacion:
            elegidos.pop()
        elegidos.append(valores[-1])
    return elegidos


def _marcas(ax, posiciones, etiquetas):
    paso = paso_marcas(len(posiciones))
    ax.set_xticks(list(posiciones)[::paso], [etiqueta(e) for e in etiquetas][::paso])


def _marcas_numericas(ax, valores):
    elegidos = marcas_separadas(valores)
    ax.set_xticks(elegidos, [etiqueta(v) for v in elegidos])


def _bastones(ax, valores, probabilidades):
    ax.vlines(valores, 0, probabilidades, color=AZUL, linewidth=2)
    ax.plot(valores, probabilidades, 'o', color=AZUL, markersize=4)
    ax.set_ylim(bottom=0)


def bastones(valores, probabilidades, titulo, eje_x, eje_y='Probabilidad'):
    """Probability function of a discrete variable: one stem per value (numeric axis)."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    _bastones(ax, valores, probabilidades)
    _marcas_numericas(ax, valores)
    ax.set_title(titulo)
    ax.set_xlabel(eje_x)
    ax.set_ylabel(eje_y)
    return _a_uri(fig)


def bastones_y_acumulada(valores, probabilidades, acumuladas, titulo, eje_x):
    """Probability function as stems and distribution function as a right-continuous step function, side by
    side (the step starts at 0 one unit before the first value and stays at its last value one unit after)."""
    fig, (izquierda, derecha) = plt.subplots(1, 2, figsize=(10, 3.6))
    _bastones(izquierda, valores, probabilidades)
    _marcas_numericas(izquierda, valores)
    izquierda.set_title('Función de probabilidad')
    izquierda.set_xlabel(eje_x)
    izquierda.set_ylabel('p(y)')
    xs = [valores[0] - 1, *valores, valores[-1] + 1]
    ys = [0, *acumuladas, acumuladas[-1]]
    derecha.step(xs, ys, where='post', color=AZUL, linewidth=1.5)
    derecha.plot(valores, acumuladas, 'o', color=AZUL, markersize=4)
    _marcas_numericas(derecha, valores)
    derecha.set_ylim(0, 1.05)
    derecha.set_title('Función de distribución')
    derecha.set_xlabel(eje_x)
    derecha.set_ylabel('F(y)')
    fig.suptitle(titulo, fontweight='bold')
    return _a_uri(fig)


def comparar_probabilidades(etiquetas, series, titulo, eje_x, eje_y='Probabilidad'):
    """Several probability functions over the same values ({name: probabilities}): one thin bar per series at
    each value, always vertical (the values are counts, read left to right)."""
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ancho = 0.8 / len(series)
    colores = plt.cm.Blues([0.45 + 0.5 * i / max(len(series) - 1, 1) for i in range(len(series))])
    for i, (nombre, valores) in enumerate(series.items()):
        ax.bar([j - 0.4 + ancho * (i + 0.5) for j in range(len(etiquetas))], valores, ancho,
               label=etiqueta(nombre), color=colores[i])
    _marcas(ax, range(len(etiquetas)), etiquetas)
    ax.set_title(titulo)
    ax.set_xlabel(eje_x)
    ax.set_ylabel(eje_y)
    ax.legend(frameon=False)
    return _a_uri(fig)


def convergencia(frecuencias, exacto, titulo):
    """Cumulative relative frequency against the number of draws, with the exact value as a line."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(range(1, len(frecuencias) + 1), frecuencias, color=AZUL, linewidth=1)
    ax.axhline(exacto, color=NOCHE, linestyle='--', linewidth=1, label=f'Valor exacto = {exacto:.4f}')
    ax.set_xscale('log')
    ax.set_title(titulo)
    ax.set_xlabel('Cantidad de extracciones (escala log)')
    ax.set_ylabel('Frecuencia relativa acumulada')
    ax.legend(frameon=False)
    return _a_uri(fig)
