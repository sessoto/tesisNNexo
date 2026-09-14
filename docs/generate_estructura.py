"""
Genera docs/estructura_repositorio.docx — documentación de la estructura del
repositorio de la tesis.

Uso (desde tesisNNexo/docs/):
    python generate_estructura.py
"""
import os
from datetime import date

from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

AZUL = RGBColor(0x1F, 0x4E, 0x79)
GRIS = RGBColor(0x60, 0x60, 0x60)
ROJO = RGBColor(0xB4, 0x45, 0x1F)

_MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
          "agosto", "septiembre", "octubre", "noviembre", "diciembre"]


def portada(doc):
    for _ in range(6):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("ESTRUCTURA DEL REPOSITORIO")
    r.bold = True
    r.font.size = Pt(26)
    r.font.color.rgb = AZUL

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("tesisNNexo")
    r.bold = True
    r.font.size = Pt(20)

    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Convolución, atención o recurrencia: comparación de arquitecturas "
                  "de redes neuronales para la clasificación de señales de tránsito "
                  "de exoplanetas en curvas de luz plegadas")
    r.italic = True
    r.font.size = Pt(11)
    r.font.color.rgb = GRIS

    for _ in range(8):
        doc.add_paragraph()
    hoy = date.today()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"{hoy.day} de {_MESES[hoy.month - 1]} de {hoy.year}")
    r.font.size = Pt(10)
    r.font.color.rgb = GRIS
    doc.add_page_break()


def h1(doc, texto):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(texto)
    r.bold = True
    r.font.size = Pt(16)
    r.font.color.rgb = AZUL


def h2(doc, texto):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(texto)
    r.bold = True
    r.font.size = Pt(12)


def txt(doc, texto, italic=False):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(texto)
    r.font.size = Pt(10.5)
    if italic:
        r.italic = True
        r.font.color.rgb = GRIS
    return p


def bullet(doc, texto):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(texto)
    r.font.size = Pt(10.5)


def arbol(doc, lineas):
    for linea in lineas:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(linea)
        r.font.name = "Consolas"
        r.font.size = Pt(9)


def tabla(doc, headers, filas, anchos):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(9.5)
    for fila in filas:
        cells = t.add_row().cells
        for i, v in enumerate(fila):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(9.5)
    for fila in t.rows:
        for i, c in enumerate(fila.cells):
            c.width = Inches(anchos[i])
    doc.add_paragraph()


def main():
    doc = Document()
    for s in doc.sections:
        s.top_margin = s.bottom_margin = Inches(1)
        s.left_margin = s.right_margin = Inches(1)
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)

    portada(doc)

    # ---------------- 1 ----------------
    h1(doc, "1. Criterio de organización")
    txt(doc,
        "Esta no es una estructura elegida por prolijidad, sino por control experimental. "
        "La tesis compara tres mecanismos que deben diferir únicamente en aquello que se "
        "evalúa, de modo que la organización del repositorio cumple una función concreta: "
        "hacer estructuralmente difícil introducir variación no controlada.")
    h2(doc, "Las cuatro exigencias")
    bullet(doc, "Un solo camino de código. Las tres variantes comparten el mismo entrenamiento; "
                "solo difieren en lo que declara su archivo de configuración.")
    bullet(doc, "La nivelación de parámetros es un paso explícito y verificable, con su propio "
                "módulo, y no un ajuste manual.")
    bullet(doc, "Quince corridas (tres variantes por cinco semillas) separadas y rastreables "
                "hasta la configuración que las produjo.")
    bullet(doc, "Los datos pesados quedan fuera del control de versiones.")

    # ---------------- 2 ----------------
    doc.add_page_break()
    h1(doc, "2. Árbol de directorios")
    arbol(doc, [
        "tesisNNexo/",
        "├── src/tesisnnexo/",
        "│   ├── __init__.py",
        "│   ├── data/",
        "│   │   ├── __init__.py",
        "│   │   ├── dv_download.py       MAST -> archivos DVT",
        "│   │   ├── koi_tce.py           cruce KOI <-> TCE",
        "│   │   └── fold.py              PHASE -> 2001 + 201 bins",
        "│   ├── models/",
        "│   │   ├── __init__.py",
        "│   │   ├── backbone.py          etapa convolucional compartida",
        "│   │   ├── blocks.py            conv | atencion | recurrencia",
        "│   │   └── build.py             arma el modelo desde la config",
        "│   ├── budget.py                nivelacion de parametros",
        "│   ├── receptive.py             medicion del campo receptivo",
        "│   ├── train.py                 una corrida = config + semilla",
        "│   └── analysis/",
        "│       ├── __init__.py",
        "│       ├── aggregate.py         media +/- desviacion estandar",
        "│       ├── significance.py      contraste contra el ruido",
        "│       └── errors.py            por periodo, profundidad, radio",
        "├── configs/",
        "│   ├── base.yaml                datos, protocolo, presupuesto",
        "│   ├── conv.yaml                block: conv",
        "│   ├── attention.yaml           block: attention",
        "│   └── recurrence.yaml          block: bilstm",
        "├── data/                        (no versionado)",
        "│   ├── raw/                     catalogo KOI, indice de TCEs",
        "│   ├── dv/                      archivos DVT descargados",
        "│   └── folded/                  curvas plegadas y bineadas",
        "├── sweeps/                      exploracion de hiperparametros",
        "│   └── study.db                 Optuna: cientos de pruebas, un archivo",
        "├── runs/                        experimento final",
        "│   ├── index.csv                registro acumulado de todas las corridas",
        "│   ├── final/                  modelos definitivos (SI versionados)",
        "│   │   ├── conv/               seed0.pth ... seed4.pth + figuras",
        "│   │   ├── attention/",
        "│   │   └── recurrence/",
        "│   ├── conv/",
        "│   │   └── 2026-09-15_base/     <fecha>_<etiqueta>",
        "│   │       ├── seed0/ ... seed4/",
        "│   │       └── summary.json     media +/- desviacion de la tanda",
        "│   ├── attention/",
        "│   └── recurrence/",
        "├── scripts/",
        "│   ├── 01_build_dataset.py",
        "│   ├── 02_match_budget.py",
        "│   └── 03_run_all.py",
        "├── docs/",
        "│   └── estructura_repositorio.docx",
        "├── tests/",
        "│   └── __init__.py",
        "├── pyproject.toml",
        "├── .gitignore",
        "└── README.md",
    ])

    # ---------------- 3 ----------------
    doc.add_page_break()
    h1(doc, "3. Responsabilidad de cada módulo")

    h2(doc, "3.1 Datos — src/tesisnnexo/data/")
    tabla(doc,
          ["Módulo", "Responsabilidad"],
          [
              ["dv_download.py", "Descarga los archivos DV Time Series desde MAST para los KIC "
                                 "requeridos. Idempotente: omite los ya presentes en disco."],
              ["koi_tce.py", "Cruza el catálogo KOI con su señal correspondiente mediante "
                             "koi_tce_plnt_num, que indica la extensión TCE del archivo DVT."],
              ["fold.py", "Toma PHASE y LC_DETREND de la extensión correspondiente, normaliza "
                          "la fase dividiendo por TPERIOD y binea a la vista global y local."],
          ],
          [1.6, 4.9])

    h2(doc, "3.2 Modelos — src/tesisnnexo/models/")
    tabla(doc,
          ["Módulo", "Responsabilidad"],
          [
              ["backbone.py", "La etapa de extracción de características, idéntica para las tres "
                              "variantes. Es lo que garantiza que no difieran fuera del mecanismo."],
              ["blocks.py", "Los tres mecanismos intercambiables, con interfaz común: entra una "
                            "secuencia de características, sale un vector."],
              ["build.py", "Construye el modelo completo a partir de un diccionario de "
                           "configuración. Es el único lugar donde se decide qué bloque se usa."],
          ],
          [1.6, 4.9])

    h2(doc, "3.3 Control experimental")
    tabla(doc,
          ["Módulo", "Responsabilidad"],
          [
              ["budget.py", "Resuelve las dimensiones internas de cada variante hasta igualar la "
                            "cantidad de parámetros entrenables. Deja registro del ajuste."],
              ["receptive.py", "Mide el campo receptivo efectivo por impulso, para verificar que "
                               "la variante convolucional cubra la totalidad de cada vista."],
              ["train.py", "Ejecuta una corrida: recibe una configuración, una semilla y una "
                           "ronda de la validación cruzada, y escribe sus resultados bajo "
                           "runs/<variante>/<fecha>_<etiqueta>/rondaNN/seed<n>/."],
          ],
          [1.6, 4.9])

    h2(doc, "3.4 Análisis — src/tesisnnexo/analysis/")
    tabla(doc,
          ["Módulo", "Responsabilidad"],
          [
              ["aggregate.py", "Reúne las corridas de cada variante y calcula media y desviación "
                               "estándar de AUC-ROC, precisión, recall y F1."],
              ["significance.py", "Determina si las diferencias entre variantes superan la "
                                  "variación atribuible al azar del entrenamiento."],
              ["errors.py", "Analiza los errores según período orbital, profundidad del tránsito, "
                            "radio planetario y relación señal-ruido."],
          ],
          [1.6, 4.9])

    # ---------------- 3.5 ----------------
    doc.add_page_break()
    h1(doc, "4. Exploracion y experimento final")
    txt(doc,
        "El proyecto separa dos actividades que suelen confundirse, y que producen volumenes "
        "de resultados muy distintos.")

    tabla(doc,
          ["", "Exploracion (sweeps/)", "Experimento final (runs/)"],
          [
              ["Proposito", "Encontrar buenos hiperparametros",
               "Comparar las tres variantes"],
              ["Volumen", "Decenas de ensayos por variante",
               "150 corridas: 10 rondas x 5 semillas x 3 variantes"],
              ["Semillas", "Una por configuracion", "Cinco por ronda, obligatorio"],
              ["Almacenamiento", "Un unico archivo SQLite de Optuna",
               "Una carpeta por corrida"],
              ["Destino", "Se descarta casi todo", "Va a la tesis"],
          ],
          [1.3, 2.6, 2.6])

    txt(doc,
        "Mantener la exploracion fuera de runs/ es lo que impide que el directorio crezca sin "
        "control: probar seis valores de learning rate con cinco semillas generaria treinta "
        "carpetas por variante. Con Optuna, esas mismas pruebas son un archivo.")

    h2(doc, "4.1 El presupuesto de parametros no se optimiza")
    txt(doc,
        "La cantidad de parametros es una restriccion del experimento, no una variable a "
        "ajustar. Por eso queda fuera del espacio de busqueda: Optuna propone la forma del "
        "modelo (learning rate, dropout, kernels, numero de capas) y budget.py despeja el "
        "ancho de las capas que hace caer el conteo dentro del presupuesto.")
    txt(doc,
        "Asi ninguna configuracion invalida llega a evaluarse, y ninguna prueba se desperdicia. "
        "Como el ancho es entero, el conteo no cae exacto: se define una tolerancia y se "
        "reporta el valor real alcanzado por cada variante.", italic=True)

    h2(doc, "4.2 Optimo por variante, mismo presupuesto de busqueda")
    txt(doc,
        "Cada arquitectura recibe su propia busqueda de hiperparametros, con identico numero "
        "de ensayos y identicos rangos. De este modo cada variante compite en su mejor forma, "
        "y la equivalencia del esfuerzo de ajuste queda declarada y es verificable.")

    h2(doc, "4.3 El registro acumulado")
    txt(doc,
        "runs/index.csv guarda una fila por corrida, con fecha, variante, etiqueta, ronda, "
        "semilla, conteo de parametros, metricas (F1 primero) y una nota libre. Es el unico archivo que hay que abrir "
        "para ver la evolucion completa del proyecto, y al estar versionado cada cambio queda "
        "fechado en el historial de Git.")
    txt(doc,
        "La etiqueta nombra una tanda de corridas: identifica bajo que condiciones se entreno "
        "ese grupo de cinco semillas (base, lr-ajustado, budget-400k). La semilla identifica la "
        "repeticion dentro de la tanda.")

    # ---------------- 4 ----------------
    doc.add_page_break()
    h1(doc, "5. El papel de las configuraciones")
    txt(doc,
        "Los cuatro archivos de configuración son el instrumento de control del experimento. "
        "base.yaml contiene todo lo que las tres variantes comparten: origen de los datos, "
        "particiones, protocolo de entrenamiento, semillas y presupuesto de parámetros. Los "
        "otros tres se limitan a declarar qué mecanismo se emplea y las dimensiones internas "
        "que la nivelación determinó para alcanzar ese presupuesto.")
    txt(doc,
        "Puestos uno al lado del otro, esos tres archivos constituyen la evidencia de que el "
        "control experimental existió: cualquier lector puede verificar que las variantes no "
        "difieren en nada más.", italic=True)

    h1(doc, "6. Versionado")
    tabla(doc,
          ["Se versiona", "Queda fuera"],
          [
              ["src/ — todo el código", "data/dv/ — unos 20 MB por estrella"],
              ["configs/ — los cuatro YAML", "data/folded/ — regenerable"],
              ["scripts/", "runs/**/*.pth — pesos entrenados"],
              ["docs/", "runs/**/figures/"],
              ["tests/", "__pycache__/"],
              ["data/raw/*.csv — catálogos", ".venv/"],
              ["runs/index.csv y metrics.json", "sweeps/*.png — graficos"],
              ["runs/final/** — pesos y figuras", ""],
              ["sweeps/study.db — la busqueda", ""],
              ["pyproject.toml", ""],
          ],
          [3.25, 3.25])
    txt(doc,
        "Las métricas en JSON conviene versionarlas aunque sean salida: pesan poco, y tener el "
        "historial de resultados en Git permite comparar contra corridas anteriores sin depender "
        "de que los archivos sigan en disco.", italic=True)

    h2(doc, "6.1 Los modelos finales")
    txt(doc,
        "Los pesos entrenados quedan fuera del control de versiones por defecto, porque cada "
        "reentrenamiento durante el desarrollo agregaria un archivo binario al historial de Git "
        "de forma permanente, y los binarios no se comprimen entre versiones.")
    txt(doc,
        "La excepcion es runs/final/. Cuando una tanda de corridas pasa a ser definitiva, se "
        "promueve a ese directorio, que si se versiona por completo: pesos, configuracion, "
        "metricas y figuras. Son los archivos que respaldan los resultados presentados en la "
        "tesis, y deben poder recuperarse clonando el repositorio.")
    txt(doc,
        "El costo es acotado: unos 1,5 MB por modelo, cerca de 22 MB por tanda completa de "
        "quince corridas. GitHub recomienda mantener los repositorios por debajo de 1 GB y "
        "bloquea archivos individuales mayores a 100 MiB, de modo que el margen es amplio.",
        italic=True)

    h1(doc, "7. Estado actual")
    txt(doc,
        "El esqueleto está creado con todos los archivos vacíos. El contenido se irá escribiendo "
        "a medida que se defina la estructura de las redes neuronales, que es la decisión "
        "pendiente de la que dependen models/, configs/ y budget.py.")

    salida = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "estructura_repositorio.docx")
    doc.save(salida)
    kb = os.path.getsize(salida) / 1024
    print(f"Documento generado: {salida}")
    print(f"Tamano: {kb:.1f} KB")


if __name__ == "__main__":
    main()
