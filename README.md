```text
tpi_estadistica_django/
├── manage.py
├── requirements.txt
├── funciones.py                   <-- Funciones propias del TFI (Parte 1: preparar, calidad, roles)
├── datos/                         <-- df_pob exportada por el Módulo 1 (<base>_df_pob.csv)
├── core/
│   ├── settings.py
│   └── urls.py
└── analisis/
    ├── services/                  <-- Lógica pura de Python/Pandas por unidad
    │   ├── __init__.py
    │   ├── data_loader.py         <-- Carga única y caché/sesión del CSV
    │   ├── modulo1_preparacion.py <-- Módulo 1 · Preparación: inspección, roles, calidad, preparar(df), export
    │   ├── comparador.py          <-- Comparar Datasets
    │   ├── graficos.py            <-- Gráficos matplotlib como imágenes PNG (pantalla e informes)
    │   ├── unidad2_descriptiva.py <-- Módulo 2 · Descriptiva: frecuencias, medidas, comparar grupos
    │   ├── unidad3_probabilidad.py<-- Módulo 3 · Conteo y Probabilidad: eventos, contingencia, conteo, simulación
    │   ├── unidad4_probabilidad.py<-- Módulo 4 · Probabilidad y Teorema de Bayes: partición, árbol, probabilidad total
    │   └── unidad5_modelos.py     <-- Módulo 5 · Variables aleatorias discretas: binomial, hipergeométrica, Poisson
    ├── templates/
    │   └── analisis/
    │       ├── base.html          <-- Navbar Bootstrap 5 + Formulario global de carga CSV
    │       ├── dashboard.html     <-- Resumen general + Diccionario de variables
    │       ├── modulo1.html
    │       ├── unidad2.html
    │       ├── unidad3.html
    │       ├── unidad4.html
    │       └── unidad5.html       <-- cada módulo tiene además sus subpáginas, su informe y sus includes/
    ├── urls.py
    ├── views.py                   <-- Módulos 1 y 2, archivos y Comparar Datasets
    └── views_modulo3.py, views_modulo4.py, views_modulo5.py
