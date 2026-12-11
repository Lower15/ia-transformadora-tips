# ¿Los mercados creen en la IA transformadora? — Proyecto final Macro III (UCEMA)

Paquete de replicación y paper en LaTeX. Los resultados (tablas y figuras) se regeneran corriendo el código sobre datos de FRED (descargados el 3/12/2026).

## Cómo correrlo

```bash
pip install pandas numpy matplotlib statsmodels
python code/event_study.py            # ventanas cortas, ventana larga (réplica), regresión
python code/local_projections.py      # proyecciones locales (especificación PRINCIPAL, inferencia HAC)
python code/placebo_lp.py --draws 2000   # test de permutación de las proyecciones locales
python code/robustez_lp.py            # robustez (sin ChatGPT, sin balances, etc.)
```

Después compilá `paper/main.tex` (Overleaf: subí la carpeta `paper/` completa; compilador pdfLaTeX).
Los datos de FRED se bajan solos y quedan en `data/fred/`.

## Muestra

Por defecto los datos y los lanzamientos llegan hasta **31/12/2025** (`--end 2025-12-31`). Los lanzamientos de 2026 quedan en `data/events.csv` pero no se usan; para incluirlos: `--end 2026-11-30` en ambos scripts (y actualizar las referencias a 2025 en el texto del paper).

## Método principal: proyecciones locales (Jordà 2005)

Para cada horizonte h = -15..+15 días hábiles (la misma ventana de ±15 días de Andrews y Farboodi):
`y(t+h) - y(t-1) = a + b_h * Lanzamiento_t + controles + error`.
Los controles cuentan cuántos días de Fed, IPC, empleo y balances caen dentro de la misma ventana, y cuántos otros lanzamientos hay en (t, t+h].

### Controles cargados en `data/controls.csv`

La Fed ya está en `data/fomc.csv`. En `data/controls.csv` hay 111 fechas:

| type | Qué es | Estado |
|---|---|---|
| `CPI` | Publicación del IPC (47 fechas, 2022–2025) | **Contrastadas con el calendario del BLS** (bls.gov/schedule/AÑO/home.htm). 2024 y 2025 completas (en 2025 el cierre del gobierno canceló el IPC de octubre; septiembre salió el 24/10 y noviembre el 18/12). 2022 y 2023: todas las que se pudieron ver coinciden; sin ver explícitamente: ago-2022, sep-2022, oct-2022, dic-2022 y ago-2023 |
| `EMPLEO` | Informe de empleo (47 fechas) | Igual. Sin ver explícitamente: ene-2023, ago-2023, mar-2022, abr-2022, ago-2022, sep-2022, oct-2022, dic-2022 |
| `BALANCES` | Resultados trimestrales de Nvidia, Microsoft, Alphabet, Meta, Amazon y Apple (69 días distintos, 2022–2025) | Todas informan después del cierre, por eso se registra el día hábil siguiente. **Confirmadas en comunicados oficiales: Microsoft (9 de 16) y Nvidia (27/08/2025 y 19/11/2025).** El resto proviene de los calendarios habituales de las empresas y no se pudo confirmar una por una; la sección de robustez del paper muestra que el resultado casi no cambia sin este control |
| `ARANCELES` | Anuncio del 2/04/2025 (después del cierre) | Registrado el 3/04/2025, día de la reacción |

Formato: una fila por fecha (`2025-05-22,BALANCES`). Se puede agregar cualquier tipo nuevo y el código lo toma solo.

## Compilar el paper

Subir la carpeta `paper/` completa a Overleaf y compilar con pdfLaTeX.
