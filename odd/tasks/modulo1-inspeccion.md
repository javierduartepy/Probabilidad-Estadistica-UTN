# Módulo 1 — inspección (guía Clase 2) y flujo de preparación visible
Make Módulo 1 follow the Clase 2 inspection protocol (Engram `tfi/guia/clase-2-inspeccion`) and the TFI Parte 1
consigna (Engram `tfi/consigna/parte-1`) end to end from the visible UI. Domain rules are configured on screen
because the app accepts any uploaded file.

## Specs
- S1 Inspección (guía §7-§11): faltantes of every column (only columns with faltantes > 0), exact duplicates,
  repeated IDs on a chosen ID column ("Duplicado exacto ≠ ID repetido"), range validation per rule
  (column, min, max), category consistency (values equal after lower/strip: "Desarrollo", "desarrollo",
  "DESARROLLO", "Desarrollo "), cross-variable validation (rule: col_a op col_b + ajuste, e.g.
  antiguedad <= edad - 18). Detect only, never modify the data.
- S2 Reglas configurables desde la pantalla, per active file (session), no hard-coded domain.
- S3 Reporte inicial de calidad (guía §12) visible in the module.
- S4 The roles assigned in the visible "Asignar roles" modal feed `preparar`; the 7 TFI consignas (calidad,
  limpieza, preparar, derivadas, clasificación, guardado) are visible, not in the hidden section.
- S5 Dates (consigna 3: "Corregir los tipos con astype o pd.to_datetime"): the user picks date columns in the
  preparation options; `preparar` converts them with `pd.to_datetime(errors='coerce', dayfirst=True)` and turns
  sentinel dates (e.g. `01/01/4000` in `rol_hasta`, meaning "no end date") into NaT, logging both in the
  bitacora. Sentinels are suggested automatically (parsed year >= 2200 or < 1900) and editable on screen.
  Detection also appears in the inspection report. Converted columns show their datetime64 dtype in the
  final types table.

## Tasks
- T1 S1 — pure functions in funciones.py + tests — inline — commit: 6a4ed24 (done)
- T2 S2-S3 — inspection card with on-screen rules + report — inline — commit: 6a4ed24 (done)
- T3 S4 — wire modal roles to preparar; show consignas section — inline — commit: 6a4ed24 (done; slice boundary)
- T4 S5 — dates and sentinel dates — worker (context backstop) — commit: see git log (done)

## Log
- L1 (user, 2026-11-29): "pero que mierda te pasa si ya tenes acceso a mi proyecto y estas viendo que yo tambien
  puedo subir archivos" — answering the proposal: points 1-3 (connect roles, inspection per guide, quality report)
  with rules configurable on screen.
- L2 Guide source: C:\Users\Usuario\Downloads\probabilidad\clase_2_probabilidad_estadistica_techsolutions.py
