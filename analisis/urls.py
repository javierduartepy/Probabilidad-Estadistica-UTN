from django.urls import path
from . import views

urlpatterns = [
    path('', views.vista_bienvenida, name='bienvenida'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('modulo-1/', views.vista_modulo1, name='modulo1'),
    path('modulo-1/tabla/', views.armar_tabla_modulo1, name='armar_tabla_modulo1'),
    path('modulo-1/tabla/eliminar/', views.eliminar_tabla_modulo1, name='eliminar_tabla_modulo1'),
    path('modulo-1/roles/', views.asignar_roles_modulo1, name='asignar_roles_modulo1'),
    path('modulo-1/roles/eliminar/', views.eliminar_roles_modulo1, name='eliminar_roles_modulo1'),
    path('modulo-1/registros/', views.guardar_registros_modulo1, name='guardar_registros_modulo1'),
    path('modulo-1/repetidas/', views.ocultar_repetidas_modulo1, name='ocultar_repetidas_modulo1'),
    path('modulo-1/completar-sn/', views.completar_sn_modulo1, name='completar_sn_modulo1'),
    path('modulo-1/clasificacion/', views.guardar_clasificacion_modulo1, name='guardar_clasificacion_modulo1'),
    path('modulo-1/dimensiones/', views.dimensiones_modulo1, name='dimensiones_modulo1'),
    path('modulo-1/descargar/<str:nombre>', views.descargar_df_pob, name='descargar_df_pob'),
    path('modulo-2/', views.vista_unidad2, name='modulo2'),
    path('modulo-3/', views.vista_unidad3, name='modulo3'),
    path('modulo-4/', views.vista_unidad4, name='modulo4'),
    path('modulo-5/', views.vista_unidad5, name='modulo5'),
    path('modulo-6/', views.vista_unidad6, name='modulo6'),
    path('modulo-7/', views.vista_unidad7, name='modulo7'),
    path('comparar/', views.vista_comparar, name='comparar'),
    path('parametrizar/', views.vista_parametrizar, name='parametrizar'),
    path('seleccionar-dataset/', views.seleccionar_dataset, name='seleccionar_dataset'),
    path('subir-dataset/', views.subir_dataset, name='subir_dataset'),
    path('eliminar-dataset/', views.eliminar_dataset, name='eliminar_dataset'),
]