"""2. Descriptiva: Clase 3 guide, points 4.1 to 7, over the work table prepared in 1. Preparación.

Every calculation follows the guide's pandas call (value_counts, value_counts(normalize=True), mean,
median, mode, min, max, var, std). Column checks raise ValueError with a Spanish message shown to the user.
"""
import pandas as pd

from . import graficos

# Text written by 'Completar con S/N' in 1. Preparación: they mean "no data", never a value.
MARCAS_VACIO = ('S/N', '-')
TIPOS_CUALITATIVOS = ('Identificador', 'Cualitativa nominal', 'Cualitativa ordinal')
MEDIDAS = {'media': 'Media', 'mediana': 'Mediana', 'moda': 'Moda'}
# Guide 4.2 columns: key, button text, table header, sum label
RELATIVAS = (('hi', 'Frecuencia relativa', 'hi', 'Σ hi'), ('porcentaje', 'Porcentaje', '%', 'Σ %'))
TIPOS_RELATIVA = tuple(r[0] for r in RELATIVAS)
# Page section each action belongs to (where its error message is shown)
SECCIONES = {'absoluta': 'absoluta', 'quitar_absoluta': 'absoluta', 'grafico_absoluta': 'absoluta',
             'relativa': 'relativa', 'central': 'central',
             'quitar_central': 'central', 'diferencia': 'central', 'dispersion': 'dispersion',
             'quitar_dispersion': 'dispersion', 'cv': 'cv', 'quitar_cv': 'cv',
             'grupos': 'grupos', 'quitar_grupos': 'grupos', 'grafico_grupos': 'grupos'}
SIN_VALOR = '—'  # shown for a std or cv_% that cannot be calculated (count < 2, mean == 0)


def formato(valor):
    """Number as the guide prints it (f'{x:,.2f}'); any other value as text."""
    if isinstance(valor, (int, float)) and not isinstance(valor, bool):
        return f'{valor:,.2f}'
    return str(valor)


def _con_dato(serie):
    """Values that carry data: no nulls, blanks or 'Completar con S/N' marks."""
    texto = serie.astype(str).str.strip()
    return serie[serie.notna() & texto.ne('') & ~texto.isin(MARCAS_VACIO)]


def numerica(serie):
    """The column's data as numbers, or None when some value is text (categorical column)."""
    datos = _con_dato(serie)
    numeros = pd.to_numeric(datos, errors='coerce')
    if datos.empty or numeros.isna().any():
        return None
    return numeros


def tipo_columna(serie):
    return 'numérica' if numerica(serie) is not None else 'texto'


def _tipos(tipos, columna):
    elegidos = tipos.get(columna) or []
    return [elegidos] if isinstance(elegidos, str) else list(elegidos)


def _validar_columna(df, columna):
    if columna not in df.columns:
        raise ValueError(f'La columna «{columna}» no está en la tabla de trabajo.')
    if _con_dato(df[columna]).empty:
        raise ValueError(f'La columna «{columna}» no tiene datos para calcular.')


def _numeros(df, columna, tipos, que):
    """Numbers of a column for a measure that needs them ('que' names it: 'la media', 'la dispersión'...).
    Text columns and columns classified as qualitative in 1. Preparación are rejected."""
    _validar_columna(df, columna)
    numeros = numerica(df[columna])
    if numeros is None:
        raise ValueError(f'No se puede calcular {que} de «{columna}»: es una columna de texto (categórica).')
    cualitativos = [t for t in _tipos(tipos or {}, columna) if t in TIPOS_CUALITATIVOS]
    if cualitativos:
        raise ValueError(f'No se puede calcular {que} de «{columna}»: está clasificada como '
                         f'{cualitativos[0]} en 1. Preparación.')
    return numeros


def columnas_numericas(df, tipos=None):
    """Columns offered by the measures that need numbers (dispersión, coeficiente de variación):
    numeric data and not classified as qualitative in 1. Preparación (codes stored as numbers)."""
    return [c for c in df.columns if numerica(df[c]) is not None
            and not any(t in TIPOS_CUALITATIVOS for t in _tipos(tipos or {}, c))]


# --- 4.1 / 4.2 Frecuencias ---

def frecuencias(df, columna, tipos=None):
    """Guide 4.1 and 4.2: fi with value_counts(), hi with normalize=True and % = hi * 100."""
    _validar_columna(df, columna)
    if 'Identificador' in _tipos(tipos or {}, columna):
        raise ValueError(f'«{columna}» es un Identificador (Clasificación de variables en 1. Preparación): '
                         'cada valor nombra un registro, su frecuencia no describe la distribución.')
    serie = df[columna]
    fi = serie.value_counts()
    if len(fi) == serie.count() > 1:
        raise ValueError(f'En «{columna}» cada valor aparece una sola vez: la frecuencia absoluta no resume nada. '
                         'Elegí una columna categórica o discreta.')
    hi = serie.value_counts(normalize=True)
    porcentaje = hi * 100
    n = len(df)
    filas = [{'categoria': formato(c), 'fi': int(fi[c]), 'hi': f'{hi[c]:.4f}', 'porcentaje': f'{porcentaje[c]:.2f}'}
             for c in fi.index]
    return {
        'columna': columna,
        'filas': filas,
        'resumen': ' · '.join(f"{f['categoria']} {f['fi']}" for f in filas),
        'suma_fi': int(fi.sum()), 'n': n, 'vacios': n - int(fi.sum()),
        'suma_hi': round(float(hi.sum()), 4), 'suma_porcentaje': round(float(porcentaje.sum()), 2),
    }


# --- 5.1 / 5.2 / 5.3 Medidas de tendencia central ---

def medida_central(df, columna, medida, tipos=None):
    """Guide 5.1 mean(), 5.2 median() and 5.3 mode() (one or several modes)."""
    if medida not in MEDIDAS:
        raise ValueError('Medida desconocida: elegí Media, Mediana o Moda.')
    _validar_columna(df, columna)
    nombre = MEDIDAS[medida]
    if medida == 'moda':
        numeros = numerica(df[columna])
        modas = (numeros if numeros is not None else _con_dato(df[columna])).mode()
        valores = [formato(m.item() if hasattr(m, 'item') else m) for m in modas]
        etiqueta = 'Modas' if len(valores) > 1 else nombre
        return {'medida': medida, 'texto': f'{etiqueta}: {" · ".join(valores)}', 'valores': valores}
    numeros = _numeros(df, columna, tipos, f'la {medida}')
    valor = float(numeros.mean() if medida == 'media' else numeros.median())
    return {'medida': medida, 'texto': f'{nombre}: {formato(valor)}', 'valores': [formato(valor)],
            'numero': valor}


# --- 5.4 Comparación de las medidas ---

def lectura_preliminar(media, mediana):
    """Guide 5.4 reading of mean vs median."""
    diferencia = media - mediana
    if abs(diferencia) < 0.01 * abs(media):
        return 'Lectura preliminar: media y mediana son muy próximas.'
    if diferencia > 0:
        return 'Lectura preliminar: la media supera a la mediana.'
    return 'Lectura preliminar: la media es menor que la mediana.'


def diferencia_media_mediana(media, mediana):
    return {'texto': f'Diferencia media - mediana: {formato(media - mediana)}',
            'lectura': lectura_preliminar(media, mediana)}


# --- 6.1 / 6.2 / 6.3 Medidas de dispersión ---

def _al_menos_dos(numeros, columna):
    """Sample variance and std divide by n - 1: with one value pandas returns NaN."""
    if len(numeros) < 2:
        raise ValueError(f'Se necesitan al menos 2 valores numéricos en «{columna}» '
                         '(la varianza muestral divide por n - 1).')
    return numeros


def dispersion(df, columna, tipos=None):
    """Guide 6.1 range (max - min), 6.2 variance var() and 6.3 standard deviation std(), each one as the
    population value (ddof=0, divides by n, the TFI's) and the sample value (ddof=1, divides by n - 1)."""
    numeros = _al_menos_dos(_numeros(df, columna, tipos, 'la dispersión'), columna)
    x_min, x_max = float(numeros.min()), float(numeros.max())
    return {'columna': columna, 'lineas': [
        f'Mínimo: {formato(x_min)}', f'Máximo: {formato(x_max)}', f'Rango: {formato(x_max - x_min)}',
        f'Varianza poblacional (ddof=0): {formato(float(numeros.var(ddof=0)))}',
        f'Varianza muestral (ddof=1): {formato(float(numeros.var(ddof=1)))}',
        f'Desvío estándar poblacional (ddof=0): {formato(float(numeros.std(ddof=0)))}',
        f'Desvío estándar muestral (ddof=1): {formato(float(numeros.std(ddof=1)))}']}


# --- 7 Coeficiente de variación ---

def coeficiente_variacion(df, columna, tipos=None):
    """Guide 7: cv = (std / mean) * 100, printed with two decimals and '%', with the population std
    (ddof=0) and with the sample std (ddof=1)."""
    numeros = _al_menos_dos(_numeros(df, columna, tipos, 'el coeficiente de variación'), columna)
    media = float(numeros.mean())
    if media == 0:
        raise ValueError(f'No se puede calcular el coeficiente de variación de «{columna}»: la media es 0.')
    cv_pob = (float(numeros.std(ddof=0)) / media) * 100
    cv_mue = (float(numeros.std(ddof=1)) / media) * 100
    return {'columna': columna, 'lineas': [f'Coeficiente de variación poblacional (ddof=0): {cv_pob:.2f}%',
                                           f'Coeficiente de variación muestral (ddof=1): {cv_mue:.2f}%']}


# Measures saved as one card per column: action (and state key) -> calculation
MEDIDAS_NUMERICAS = {'dispersion': dispersion, 'cv': coeficiente_variacion}


# --- 10 / 10.1 / 11 Comparar grupos ---

def columnas_agrupacion(df, tipos=None):
    """Columns offered to group by: categorical (text, or numbers classified as qualitative in
    1. Preparación), never an Identificador nor a column where every value appears once."""
    numericas = set(columnas_numericas(df, tipos))
    return [c for c in df.columns if c not in numericas and _agrupable(df[c], _tipos(tipos or {}, c))]


def _agrupable(serie, tipos_columna):
    datos = _con_dato(serie)
    return 'Identificador' not in tipos_columna and datos.nunique() < len(datos)


def _titulo_grupos(grupo, numerica):
    return f'{grupo} × {numerica}'


def _sin_valor(valor, texto):
    return SIN_VALOR if pd.isna(valor) else texto(valor)


def comparar_grupos(df, grupo, numerica, tipos=None, grafico=False):
    """Notebook 10 / 10.1: groupby(grupo)[numerica].agg(count, mean, median, std) with the population std
    (ddof=0) and the sample std (ddof=1), and cv_% = (std / mean) * 100 with each, sorted by mean (highest
    first); 11: group with the highest mean and with the highest relative heterogeneity (population CV, TFI).
    Rows without data in either column are left out (count shows the rest). 'grafico' adds the comparative
    box plot of those same rows, one box per group in the table order."""
    if grupo == numerica:
        raise ValueError('Elegí columnas distintas para agrupar y para resumir.')
    _validar_columna(df, grupo)
    if grupo not in columnas_agrupacion(df, tipos):
        raise ValueError(f'«{grupo}» no es una columna categórica para agrupar.')
    numeros = _numeros(df, numerica, tipos, 'la comparación de grupos')
    claves = _con_dato(df.loc[numeros.index, grupo])
    if claves.empty:
        raise ValueError(f'No hay registros con dato en «{grupo}» y en «{numerica}» a la vez.')
    por_grupo = numeros.loc[claves.index].groupby(claves)
    tabla = por_grupo.agg(['count', 'mean', 'median', 'std'])
    tabla['std_pob'] = por_grupo.std(ddof=0)
    # cv_% only where it is defined: at least 2 cases (sample std) and a mean other than 0; the population
    # CV keeps the same rule so both columns describe the same groups
    divisor = tabla['mean'].where(tabla['mean'] != 0)
    tabla['cv_%'] = (tabla['std'] / divisor * 100).where(tabla['count'] >= 2)
    tabla['cv_pob'] = (tabla['std_pob'] / divisor * 100).where(tabla['count'] >= 2)
    tabla = tabla.sort_values('mean', ascending=False, kind='stable')
    filas = [{'grupo': formato(g), 'count': int(f['count']), 'mean': formato(float(f['mean'])),
              'median': formato(float(f['median'])),
              'std_pob': _sin_valor(f['std_pob'], lambda v: formato(float(v))),
              'std_mue': _sin_valor(f['std'], lambda v: formato(float(v))),
              'cv_pob': _sin_valor(f['cv_pob'], lambda v: f'{v:.2f}%'),
              'cv_mue': _sin_valor(f['cv_%'], lambda v: f'{v:.2f}%')}
             for g, f in tabla.iterrows()]
    g_media = tabla['mean'].idxmax()
    cvs = tabla['cv_pob'].dropna()
    if cvs.empty:
        mayor_cv = ('Grupo con mayor heterogeneidad relativa: no se puede calcular '
                    '(ningún grupo tiene al menos 2 casos y media distinta de 0).')
    else:
        g_cv = cvs.idxmax()
        mayor_cv = f'Grupo con mayor heterogeneidad relativa: {formato(g_cv)} ({cvs[g_cv]:.2f}%)'
    imagen = None
    if grafico:
        valores = dict(iter(por_grupo))
        imagen = graficos.cajas([valores[g].tolist() for g in tabla.index], [formato(g) for g in tabla.index],
                                f'{numerica} según {grupo}', numerica)
    return {'grupo': grupo, 'numerica': numerica, 'titulo': _titulo_grupos(grupo, numerica), 'filas': filas,
            'mayor_media': f'Grupo con mayor media: {formato(g_media)} ({formato(float(tabla.loc[g_media, "mean"]))})',
            'mayor_cv': mayor_cv, 'grafico': imagen}


# --- Saved results of the page, recalculated on every visit ---

def estado_vacio():
    return {'absolutas': [], 'relativas': {}, 'centrales': [], 'grupos': [],
            'graficos_absoluta': [], 'graficos_grupos': [],
            **{clave: [] for clave in MEDIDAS_NUMERICAS}}


def registrar(estado, df, tipos, accion, columna, opcion=''):
    """Validate one request and apply it to the saved state (ValueError with the message otherwise)."""
    if accion == 'absoluta':
        frecuencias(df, columna, tipos)
        if columna not in estado['absolutas']:
            estado['absolutas'].append(columna)
    elif accion == 'quitar_absoluta':
        # removing fi also removes its relative frequency and percentage
        if columna not in estado['absolutas']:
            raise ValueError(f'No hay una frecuencia absoluta de «{columna}» para eliminar.')
        estado['absolutas'].remove(columna)
        estado['relativas'].pop(columna, None)
        if columna in estado.get('graficos_absoluta', []):
            estado['graficos_absoluta'].remove(columna)
    elif accion == 'grafico_absoluta':
        # bar chart of a Frecuencia absoluta card, drawn only when asked for
        if columna not in estado['absolutas']:
            raise ValueError(f'Primero calculá la frecuencia absoluta de «{columna}».')
        frecuencias(df, columna, tipos)
        hechos = estado.setdefault('graficos_absoluta', [])  # sessions saved before charts lack the key
        if columna not in hechos:
            hechos.append(columna)
    elif accion == 'relativa':
        if opcion not in TIPOS_RELATIVA:
            raise ValueError('Elegí Frecuencia relativa o Porcentaje.')
        if columna not in estado['absolutas']:
            raise ValueError(f'Primero calculá la frecuencia absoluta de «{columna}».')
        hechas = estado['relativas'].setdefault(columna, [])
        if opcion not in hechas:
            hechas.append(opcion)
            hechas.sort(key=TIPOS_RELATIVA.index)
    elif accion == 'central':
        medida_central(df, columna, opcion, tipos)
        if [columna, opcion] not in estado['centrales']:
            estado['centrales'].append([columna, opcion])
    elif accion == 'diferencia':
        hechas = {m for c, m in estado['centrales'] if c == columna}
        if not {'media', 'mediana'} <= hechas:
            raise ValueError(f'Primero calculá la media y la mediana de «{columna}».')
        if 'diferencia' not in hechas:
            estado['centrales'].append([columna, 'diferencia'])
    elif accion == 'quitar_central':
        # one card per column: clearing it removes its mean, median and mode together
        quedan = [c for c in estado['centrales'] if c[0] != columna]
        if len(quedan) == len(estado['centrales']):
            raise ValueError(f'No hay medidas de «{columna}» para limpiar.')
        estado['centrales'] = quedan
    elif accion in MEDIDAS_NUMERICAS:
        MEDIDAS_NUMERICAS[accion](df, columna, tipos)
        hechas = estado.setdefault(accion, [])  # sessions saved before this measure existed lack the key
        if columna not in hechas:
            hechas.append(columna)
    elif accion.startswith('quitar_') and accion[len('quitar_'):] in MEDIDAS_NUMERICAS:
        hechas = estado.get(accion[len('quitar_'):], [])
        if columna not in hechas:
            raise ValueError(f'No hay resultados de «{columna}» para limpiar.')
        hechas.remove(columna)
    elif accion == 'grupos':
        # opcion is the numeric column summarized by the groups of 'columna'
        comparar_grupos(df, columna, opcion, tipos)
        hechas = estado.setdefault('grupos', [])
        if [columna, opcion] not in hechas:
            hechas.append([columna, opcion])
    elif accion == 'quitar_grupos':
        hechas = estado.get('grupos', [])
        if [columna, opcion] not in hechas:
            raise ValueError(f'No hay una comparación «{_titulo_grupos(columna, opcion)}» para limpiar.')
        hechas.remove([columna, opcion])
        if [columna, opcion] in estado.get('graficos_grupos', []):
            estado['graficos_grupos'].remove([columna, opcion])
    elif accion == 'grafico_grupos':
        # comparative box plot of a Comparar grupos card, drawn only when asked for
        if [columna, opcion] not in estado.get('grupos', []):
            raise ValueError(f'No hay una comparación «{_titulo_grupos(columna, opcion)}» para graficar.')
        comparar_grupos(df, columna, opcion, tipos)
        hechos = estado.setdefault('graficos_grupos', [])
        if [columna, opcion] not in hechos:
            hechos.append([columna, opcion])
    else:
        raise ValueError('Acción desconocida.')


def resultados(estado, df, tipos):
    """Saved requests recalculated on the current table; requests whose column left the table are skipped."""
    absolutas = []
    for columna in estado['absolutas']:
        try:
            tabla = frecuencias(df, columna, tipos)
        except ValueError:
            continue
        hechas = estado['relativas'].get(columna, [])
        sumas = {'hi': tabla['suma_hi'], 'porcentaje': tabla['suma_porcentaje']}
        relativas = [{'clave': clave, 'boton': boton, 'encabezado': encabezado, 'hecha': clave in hechas,
                      'suma': f'{suma} = {sumas[clave]}',
                      'filas': [(f['categoria'], f[clave]) for f in tabla['filas']]}
                     for clave, boton, encabezado, suma in RELATIVAS]
        grafico = None
        if columna in estado.get('graficos_absoluta', []):
            grafico = graficos.barras([f['categoria'] for f in tabla['filas']], [f['fi'] for f in tabla['filas']],
                                      f'Frecuencia absoluta de {columna}', 'Frecuencia absoluta (fi)')
        absolutas.append({**tabla, 'relativas': relativas, 'grafico': grafico})
    centrales = {}
    pide_diferencia = set()
    for columna, medida in estado['centrales']:
        if medida == 'diferencia':
            pide_diferencia.add(columna)
            continue
        try:
            centrales.setdefault(columna, {})[medida] = medida_central(df, columna, medida, tipos)
        except ValueError:
            continue
    tendencia = []
    for columna, m in centrales.items():
        if not m:
            continue
        ambas = 'media' in m and 'mediana' in m
        tendencia.append({
            'columna': columna, 'medidas': [m[k] for k in MEDIDAS if k in m],
            'puede_diferencia': ambas and columna not in pide_diferencia,
            'diferencia': (diferencia_media_mediana(m['media']['numero'], m['mediana']['numero'])
                           if ambas and columna in pide_diferencia else None),
        })
    numericas = {clave: _recalcular(calculo, estado.get(clave, []), df, tipos)
                 for clave, calculo in MEDIDAS_NUMERICAS.items()}
    con_grafico = estado.get('graficos_grupos', [])
    grupos = _recalcular(lambda d, par, t: comparar_grupos(d, *par, t, grafico=par in con_grafico),
                         estado.get('grupos', []), df, tipos)
    return {'absolutas': absolutas, 'tendencia': tendencia, 'grupos': grupos, **numericas}


def _recalcular(calculo, pedidos, df, tipos):
    tarjetas = []
    for pedido in pedidos:
        try:
            tarjetas.append(calculo(df, pedido, tipos))
        except ValueError:
            continue
    return tarjetas
