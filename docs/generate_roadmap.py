"""
Genera docs/hoja_de_ruta.docx — el orden de acción de la tesis, con
dependencias, decisiones pendientes y trazabilidad hacia los objetivos
específicos de la propuesta inscrita.

Se regenera, no se edita a mano.

Uso (desde tesisNNexo/docs/):
    python generate_roadmap.py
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
VERDE = RGBColor(0x2E, 0x6B, 0x35)

_MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
          "agosto", "septiembre", "octubre", "noviembre", "diciembre"]


# ---------------------------------------------------------------- primitivas

def portada(doc):
    for _ in range(6):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("HOJA DE RUTA")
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

    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Orden de acción, dependencias y decisiones pendientes")
    r.font.size = Pt(11)
    r.font.color.rgb = GRIS

    for _ in range(6):
        doc.add_paragraph()
    hoy = date.today()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"{hoy.day} de {_MESES[hoy.month - 1]} de {hoy.year}")
    r.font.size = Pt(10)
    r.font.color.rgb = GRIS

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Entrega: diciembre de 2026")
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


def check(doc, texto):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.25)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run("\u2610  ")
    r.font.size = Pt(11)
    r = p.add_run(texto)
    r.font.size = Pt(10.5)


def mono(doc, lineas):
    for linea in lineas:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(linea)
        r.font.name = "Consolas"
        r.font.size = Pt(9)
    doc.add_paragraph()


def nota(doc, etiqueta, texto, color=ROJO):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.25)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run(etiqueta + "  ")
    r.bold = True
    r.font.size = Pt(10.5)
    r.font.color.rgb = color
    r = p.add_run(texto)
    r.font.size = Pt(10.5)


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


def paso(doc, numero, titulo, bloquea=None, depende=None, estado=None):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(f"{numero}  ")
    r.bold = True
    r.font.size = Pt(12)
    r.font.color.rgb = AZUL
    r = p.add_run(titulo)
    r.bold = True
    r.font.size = Pt(12)
    partes = []
    if estado:
        partes.append(estado)
    if depende:
        partes.append(f"depende de: {depende}")
    if bloquea:
        partes.append(f"bloquea: {bloquea}")
    if partes:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run("   \u2022  ".join(partes))
        r.font.size = Pt(9)
        r.italic = True
        r.font.color.rgb = GRIS


# ---------------------------------------------------------------- documento

def main():
    doc = Document()
    for s in doc.sections:
        s.top_margin = s.bottom_margin = Inches(1)
        s.left_margin = s.right_margin = Inches(1)
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)

    portada(doc)

    # ============================================================ 1
    h1(doc, "1. Para qué sirve este documento")
    txt(doc,
        "Este es el orden de acción de la tesis, no su descripción. El qué y el porqué "
        "están en CONTEXTO.md y en la propuesta inscrita; acá está únicamente el "
        "siguiente paso, qué lo bloquea y qué se desbloquea al terminarlo.")
    txt(doc,
        "Cada fase se da por cerrada solo cuando su criterio de cierre se puede "
        "verificar. La sección 8 reúne aparte las decisiones que hay que tomar y que "
        "no son trabajo de programación: son las que, si se posponen, detienen todo lo "
        "que viene detrás.")

    h2(doc, "Convenciones del proyecto que aplican acá")
    bullet(doc, "Las decisiones son del usuario. Ante un punto de decisión se pregunta primero.")
    bullet(doc, "Soluciones de fondo, no parches.")
    bullet(doc, "Verificar empíricamente antes de afirmar.")
    bullet(doc, "Los procesos largos se lanzan supervisados, no desacoplados.")
    bullet(doc, "Se documenta lo descartado, con su justificación.")

    # ============================================================ 2
    doc.add_page_break()
    h1(doc, "2. Punto de partida")
    txt(doc, "Estado verificado al 10 de septiembre de 2026.")

    h2(doc, "Terminado")
    tabla(doc,
          ["Componente", "Evidencia"],
          [["Esqueleto del repositorio", ".gitignore verificado archivo por archivo"],
           ["Repositorio remoto", "github.com/sessoto/tesisNNexo, privado; "
                                  "ramas produccion y experimental"],
           ["Documentación", "estructura_repositorio.docx y hoja_de_ruta.docx, "
                             "con sus generadores"],
           ["data/koi_tce.py", "155 líneas; catálogo en disco"],
           ["Catálogo", "6.280 KOIs sobre 5.426 estrellas (2.737 pos / 3.543 neg)"],
           ["data/dv_download.py", "209 líneas; idempotente vía _indice.json"],
           ["scripts/01_build_dataset.py", "79 líneas; inhibe la suspensión"],
           ["Descarga COMPLETA", "5.005 estrellas con DVT (92,2%), 95,2 GB, "
                                 "8,26 h en dos tandas, sin errores"],
           ["Plegado COMPLETO", "5.819 muestras de 2.202 valores, conciliadas "
                                 "contra el catálogo sin huérfanos"],
           ["Conjunto de trabajo", "5.819 KOIs (2.733 pos / 3.086 neg) sobre "
                                   "4.985 estrellas, razón neg:pos = 1,129"]],
          [2.3, 4.2])

    h2(doc, "Vacío (archivos de 0 bytes)")
    mono(doc, [
        "src/tesisnnexo/data/fold.py          models/backbone.py",
        "src/tesisnnexo/budget.py             models/blocks.py",
        "src/tesisnnexo/receptive.py          models/build.py",
        "src/tesisnnexo/train.py              analysis/aggregate.py",
        "configs/base.yaml                    analysis/significance.py",
        "configs/conv.yaml                    analysis/errors.py",
        "configs/attention.yaml               scripts/02_match_budget.py",
        "configs/recurrence.yaml              scripts/03_run_all.py",
        "README.md                            pyproject.toml",
    ])

    nota(doc, "RESPALDADO",
         "El trabajo está en github.com/sessoto/tesisNNexo, privado, con las ramas "
         "produccion y experimental. Los DVT y las curvas plegadas quedan fuera del "
         "versionado por .gitignore, verificado con git add --dry-run.", VERDE)

    # ============================================================ 3
    doc.add_page_break()
    h1(doc, "3. El camino completo, de un vistazo")
    tabla(doc,
          ["Fase", "Contenido", "Depende de", "Cierra cuando"],
          [["0. Respaldo  ✓", "Repositorio remoto y primer commit", "—",
            "CERRADA el 9-sep-2026"],
           ["1. Datos  ✓", "Descarga y plegado a 2001+201 bins", "—",
            "CERRADA el 10-sep-2026 · 5.819 muestras"],
           ["2. Arquitectura", "Las tres redes, presupuesto y campo receptivo", "—",
            "las tres variantes se instancian dentro de tolerancia"],
           ["3. Entrenamiento", "Búsqueda por variante y corridas con semillas", "1 y 2",
            "runs/index.csv con las corridas completas"],
           ["4. Análisis", "Agregación, significancia y errores", "3",
            "hay una respuesta a la pregunta de tesis"],
           ["5. Escritura", "Documento final", "4", "entrega"]],
          [1.1, 2.3, 1.1, 2.0])

    nota(doc, "CUELLO DE BOTELLA",
         "Con la fase 1 cerrada, la fase 2 es el único frente abierto y el único "
         "que bloquea trabajo. Es la más larga y la única que no puede empezarse "
         "con trabajo mecánico: exige decidir la estructura de las tres redes. De "
         "sus cinco decisiones, la del punto de inserción ya está tomada.")

    # ============================================================ 4
    doc.add_page_break()
    h1(doc, "FASE 0 — Respaldo")
    txt(doc, "Cerrada el 9 de septiembre de 2026, salvo el paso 0.3.", italic=True)

    paso(doc, "0.1", "Repositorio remoto",
         estado="HECHO")
    bullet(doc, "github.com/sessoto/tesisNNexo, privado. Puede abrirse al público "
                "al momento de la entrega.")
    bullet(doc, "Ramas produccion (por defecto) y experimental, sin master. "
                "La promoción va siempre de experimental a produccion.")

    paso(doc, "0.2", "Primer commit y push",
         estado="HECHO")
    bullet(doc, "Verificado con git add --dry-run que .gitignore excluye data/dv/, "
                "data/folded/ y los pesos, y que la regla !runs/final/** sigue "
                "prevaleciendo sobre *.pth.")
    bullet(doc, "Se versionan: código, configuraciones, runs/index.csv, los metrics.json "
                "y config.yaml de cada corrida, sweeps/study.db y todo runs/final/.")

    paso(doc, "0.3", "Rellenar README.md y pyproject.toml",
         estado="PENDIENTE — lo único que queda de esta fase")
    bullet(doc, "pyproject.toml es necesario para instalar el paquete en modo editable "
                "y evitar el sys.path.insert que hoy usa scripts/01_build_dataset.py.")

    nota(doc, "CIERRE",
         "git push responde sin error y el repositorio remoto no contiene ningún "
         "archivo DVT.", VERDE)

    # ============================================================ 5
    doc.add_page_break()
    h1(doc, "FASE 1 — Datos")

    paso(doc, "1.1", "Descarga de los productos DV",
         estado="COMPLETA el 10-sep-2026")
    bullet(doc, "5.005 estrellas con DVT de 5.426 (92,2%); 421 no lo tienen en MAST.")
    bullet(doc, "95,2 GB en D:/tesisNNexo/dv, 8,26 h en dos tandas, sin errores.")
    bullet(doc, "KOIs con estrella descargada: 5.856 de 6.280 (93,2%). Tras el "
                "plegado quedan 5.819, porque 37 piden una extensión TCE que el DVT "
                "no tiene.")
    bullet(doc, "La razón neg:pos bajó de 1,29 a 1,14: las pérdidas cayeron casi "
                "enteras del lado de los negativos.")
    bullet(doc, "Para rehacerla o completarla, el proceso es idempotente:")
    mono(doc, ["python scripts/01_build_dataset.py --destino D:/tesisNNexo/dv"])

    paso(doc, "1.2", "Ancho de la ventana local",
         estado="RESUELTO el 10-sep-2026: k = 4")
    bullet(doc, "Se adopta el criterio del linaje AstroNet: cuatro duraciones de "
                "tránsito a cada lado del centro, ventana de ocho duraciones de ancho.")
    bullet(doc, "Verificado en dos fuentes independientes: la sección 3.1 de "
                "Hernàndez-Carnerero et al. (2025) y el archivo configurations.py "
                "del repositorio google-research/exoplanet-ml.")
    bullet(doc, "El tránsito queda ocupando el octavo central de la vista local, "
                "unos 25 de los 201 bins, para todas las estrellas.")

    paso(doc, "1.3", "Normalización de la vista",
         estado="RESUELTO el 10-sep-2026: criterio AstroNet")
    bullet(doc, "Restar la mediana de la vista y dividir por el valor absoluto del "
                "mínimo resultante. Fondo en 0, punto más profundo en −1 exactamente.")
    bullet(doc, "Cada vista se normaliza por separado, con su propia mediana y su "
                "propio mínimo.")
    bullet(doc, "No se agrega escalar de profundidad: las tres variantes reciben "
                "vista global y vista local, nada más.")
    bullet(doc, "Está acotado por construcción, de modo que no hace falta clipping — "
                "y el clipping ya causó un problema documentado en NewWorlds.")
    nota(doc, "REGLA ESTRUCTURAL — CUÁNDO SE NORMALIZA",
         "Una sola vez, dentro de fold.py, al escribir data/folded/. Los CSV en "
         "disco ya salen normalizados; train.py y cualquier inferencia leen de ahí y "
         "no vuelven a tocarlos. Si hace falta normalizar una estrella nueva, se "
         "importa la misma función de fold.py, nunca se reimplementa. El bug del 20 "
         "de mayo en NewWorlds no fue de fórmula sino de momento: la misma "
         "normalización aplicada en puntos distintos dio escalas 16 veces distintas "
         "entre entrenamiento e inferencia.", VERDE)

    paso(doc, "1.4", "Escribir fold.py",
         estado="HECHO el 10-sep-2026 · 5.819 muestras")
    bullet(doc, "Leer PHASE y LC_DETREND de la extensión TCE_<n> que indica koi_tce_plnt_num.")
    bullet(doc, "Vista global: 2001 bins sobre PHASE en [−TPERIOD/2, +TPERIOD/2). "
                "Paso y ancho iguales, Δ = δ = TPERIOD/2001. Bins contiguos.")
    bullet(doc, "Vista local: 201 bins sobre PHASE en [−4·TDUR, +4·TDUR]. "
                "Paso Δ = 8·TDUR/201, ancho δ = 0,16·TDUR. Los bins se solapan "
                "unas cuatro veces: es una mediana móvil, no un histograma.")
    bullet(doc, "Valor de cada bin: la mediana de los puntos que caen dentro. "
                "Bins vacíos: interpolación lineal.")
    bullet(doc, "Salida real: 186 MB para las 5.819 muestras. El formato CSV "
                "rellena la columna local con NaN hasta 2001 filas, de modo que el "
                "90% de cada archivo es relleno. Se evaluó pasar a .npy (52 MB, "
                "lectura 4× más rápida) y se decidió no hacerlo: cargar el dataset "
                "entero cuesta 3 s en CSV, que no es cuello de botella de nada.")
    nota(doc, "VERIFICAR CONTRA UN ARCHIVO REAL",
         "PHASE está en días y TDUR, en la cabecera del DVT, casi con seguridad en "
         "horas — igual que koi_duration. Si es así hay que dividir por 24 antes de "
         "usarla. Es un error que no rompe nada: deja una ventana 24 veces más ancha "
         "y curvas locales que parecen planas. Comprobarlo antes de correr las 6.280 "
         "muestras.")

    nota(doc, "NO USAR",
         "MODEL_INIT. Medido sobre KIC 1293031: dispersión fuera de tránsito de 0 ppm "
         "exactos. Es el modelo ajustado por NASA, no una medición, y DV se lo ajusta "
         "a todo TCE sea planeta o no.")

    nota(doc, "LECCIONES DE NEWWORLDS QUE APLICAN ACÁ",
         "El clipping simétrico a 5 sigma descarta los puntos más profundos del "
         "tránsito, es decir la señal. Un drop_duplicates colapsa los sistemas "
         "multi-planeta: el catálogo tiene 5.426 estrellas para 6.280 KOIs, de modo "
         "que 854 KOIs comparten estrella con otro.")

    paso(doc, "1.5", "Verificar el conjunto plegado",
         estado="HECHO el 10-sep-2026")
    bullet(doc, "Conciliación exacta: 5.819 con archivo + 424 sin DVT + 37 sin la "
                "extensión TCE = 6.280, el catálogo entero. Cero huérfanos, cero "
                "colisiones de nombre.")
    bullet(doc, "60 muestras al azar: mediana 0, mínimo −1, sin NaN, 2001+201 "
                "valores. Cero con problemas.")
    bullet(doc, "Inspección visual de cinco casos: el secundario de una binaria "
                "aparece en la vista global, y un negativo de ruido se delata ahí "
                "aunque su vista local parezca un tránsito limpio.")

    nota(doc, "CERRADA el 10 de septiembre de 2026",
         "data/folded/ contiene 5.819 muestras de 2.202 valores. Positivos 2.733, "
         "negativos 3.086, razón neg:pos 1,129, sobre 4.985 estrellas. 455 muestras "
         "(7,8%) con la ventana local recortada por ser más ancha que la órbita.",
         VERDE)

    # ============================================================ 6
    doc.add_page_break()
    h1(doc, "FASE 2 — Arquitectura")
    txt(doc,
        "Es el aporte central de la tesis: lo que Hernàndez-Carnerero et al. (2025) no "
        "hicieron. Todo lo de esta fase existe para que las diferencias que se midan "
        "después sean atribuibles al mecanismo y a nada más.")

    paso(doc, "2.1", "Definir la estructura de las tres redes",
         bloquea="2.2, 2.3, 2.4, 2.5", estado="CERRADO el 10-sep-2026 · las 8 decisiones tomadas")
    txt(doc, "Trabajo de diseño, no de programación. Es lo que hoy detiene tres módulos, "
             "cuatro configuraciones y el nivelador de presupuesto. Ver la sección 8 "
             "para el detalle de lo que falta decidir.")
    nota(doc, "TOMADA — PUNTO DE INSERCIÓN DEL MECANISMO",
         "Profundidad simétrica, dos bloques por rama: la vista global llega al "
         "mecanismo con 500 pasos y la local con 50. Las dos ramas llevan la misma "
         "profundidad de extracción, que es más limpio de defender en una tesis "
         "sobre control experimental. Costo estimado: unas 8× más que la "
         "alternativa de 62 pasos, y ese costo cae casi entero sobre la variante "
         "recurrence, porque la atención a 500 pasos son 7,8 MB y unos 4 ms.",
         VERDE)
    nota(doc, "TOMADA — EL MECANISMO DE CADA VARIANTE",
         "Los tres son operadores secuencia-a-secuencia con campo receptivo "
         "global, seguidos del mismo pooling y la misma cabeza. conv: pila de 8 "
         "bloques residuales dilatados, kernel 3, dilataciones 1·2·4·8·16·32·64·"
         "128, que dan RF 511 y cubren los 500 pasos de la vista global. Apilando "
         "convoluciones normales harían falta 250 capas. attention: atención "
         "multi-cabezal. recurrence: BiLSTM. La alternativa para conv era apilar "
         "pooling hasta L=1, descartada por ser un operador de submuestreo "
         "mientras las otras dos preservan el largo.", VERDE)
    nota(doc, "TOMADA — NIVELACIÓN DEL PRESUPUESTO",
         "500.000 a 600.000 parámetros por arquitectura, aplicados al mecanismo "
         "más sus proyecciones; la extracción y la cabeza se suman por encima, "
         "porque son idénticas en las tres variantes y no afectan la comparación. "
         "Cada mecanismo tiene su propio ancho interno C_mec, al que se entra y "
         "del que se sale con dos proyecciones de kernel 1. Hace falta porque a "
         "igual presupuesto la atención necesita 2,5× los canales de la "
         "convolución, y la etapa compartida entrega un solo ancho. budget.py "
         "tiene que contar las proyecciones: dependen de C_mec, y sin ellas las "
         "tres se pasarían del presupuesto en distinta medida.", VERDE)
    nota(doc, "TOMADA — LA ETAPA DE EXTRACCIÓN COMPARTIDA",
         "C_comp = 64, con dos bloques por rama de dos convoluciones k=5 más "
         "maxpool: 2001→1000→500 y 201→100→50. Cuesta 36.192 parámetros por rama. "
         "Campo receptivo 28 bins, que es lo que alcanza a ver un tránsito entero "
         "en la vista local, donde k=4 lo fija en ~25 bins para todas las "
         "estrellas. Con una sola convolución por bloque el RF sería 16 y no "
         "llegaría. RF 40 se evaluó y se descartó: gana 4,8 puntos de cobertura "
         "local, casi todos en ventanas recortadas, y la extracción empezaría a "
         "hacer contexto. C_comp = 64 da capacidad 500×64 = 32.000, el doble de "
         "AstroNet, porque §5.5 dejó L en 500 en vez de comprimir a 62.", VERDE)
    nota(doc, "TOMADA — LAS RAMAS Y LA PROFUNDIDAD DEL MECANISMO",
         "Invariante: las dos ramas nunca se mezclan. Cada una tiene su "
         "extracción, su mecanismo y su proyección, y se juntan solo en la "
         "cabeza. El presupuesto se reparte entre ambas, de modo que C_mec baja "
         "un 30%. Profundidad del mecanismo: conv fija en 8 bloques para la "
         "global y 5 para la local, porque para la convolución la profundidad ES "
         "el alcance; attention y recurrence con el número de capas como "
         "hiperparámetro de Optuna con rangos idénticos, porque una sola capa ya "
         "cubre toda la secuencia y apilar agrega capacidad, no cobertura. "
         "Fijar 1 por decreto le daría a conv 8 capas de composición contra 1 de "
         "las otras, al mismo presupuesto.", VERDE)
    nota(doc, "TOMADA — LA CABEZA DE FUSIÓN",
         "Pooling promedio + máximo por rama, concat 256, una capa oculta de 128 "
         "con dropout y salida lineal: 33.025 parámetros, el 5,0% del modelo. El "
         "pooling no destruye la posición porque el mecanismo ya la integró en "
         "los canales. La capa oculta hace falta porque, al no mezclarse nunca "
         "las ramas, la cabeza es el único lugar donde las dos vistas pueden "
         "interactuar, y una cabeza lineal solo suma evidencia: no puede "
         "representar 'profundo en la local Y sin secundario en la global'. Se "
         "eligió la más chica que permite esa interacción, para dejarle el "
         "trabajo al mecanismo. Descartadas: la de AstroNet (93% del modelo) y la "
         "réplica de HC2025 (11,7%, y su ancho está tuneado para su "
         "arquitectura).", VERDE)
    nota(doc, "TOMADA — EL ESPACIO DE BÚSQUEDA DE OPTUNA",
         "Rangos comunes idénticos: lr log-uniforme [1e-5, 1e-2], dropout de "
         "cabeza [0 – 0,25], dropout del mecanismo [0 – 0,35], weight decay "
         "log-uniforme [1e-8, 1e-3], batch en {16, 32, 64}. Los de dropout se "
         "corrigieron contra las fuentes: HC2025 no usa dropout en ninguna parte "
         "y el configurations.py de AstroNet declara 0,0. Específicos por "
         "variante: número de capas en {1,2,3} para attention y recurrence, "
         "cabezales en {2,4,8} para attention; en conv la profundidad está fija. "
         "Una arquitectura a la vez, en tandas de 5 pruebas, 20 épocas por "
         "prueba, con MedianPruner(n_startup_trials=5, n_warmup_steps=8). "
         "Separar los estudios por variante elimina el sesgo de pruning, porque "
         "el podador compara contra la mediana de la propia familia. La "
         "persistencia es nativa de Optuna en sweeps/study.db.", VERDE)
    nota(doc, "TOMADA — LA TOLERANCIA DEL PRESUPUESTO",
         "Techo duro de 700.000 parámetros para la parte comparada —mecanismo "
         "más proyecciones— y sin piso: budget.py toma el mayor C_mec que entre. "
         "Como C_mec es entero el conteo nunca cae exacto, pero las tres quedan "
         "pegadas al techo desde abajo, dentro de un 2,1% entre sí. El modelo "
         "completo queda en unos 800.000, de los cuales el 86,8% es la parte "
         "comparada. CRÍTICO para budget.py: C_mec no se puede despejar con una "
         "fórmula analítica, hay que instanciar el módulo y contar. Las fórmulas "
         "a mano erraban por abajo porque el BiLSTM de PyTorch tiene dos "
         "vectores de sesgo y no uno, y porque las capas de normalización "
         "cuentan.", VERDE)
    nota(doc, "RESTRICCIÓN MEDIDA QUE LIMITA ESTA DECISIÓN",
         "La atención es O(L²) en tiempo y en memoria; el BiLSTM es O(L). Medido en este "
         "equipo (CONTEXTO.md, sección 16): el cruce de costo entre ambos está cerca de "
         "los 1.000 pasos, y a 16.000 pasos la atención ya no entra en memoria. La vista "
         "global son 2001 bins, de modo que atender directamente sobre ella no es una "
         "opción viable acá. La etapa convolucional inicial compartida, que el plan ya "
         "incluye como control experimental, resulta ser además lo que hace ejecutable a "
         "la variante attention. ExoNet aplica su atención sobre unos 31 pasos "
         "comprimidos por esta misma razón.")

    paso(doc, "2.2", "models/backbone.py, blocks.py, build.py",
         estado="HECHO el 10-sep-2026")
    bullet(doc, "backbone.py: la etapa convolucional inicial, idéntica en las tres variantes.")
    bullet(doc, "blocks.py: los tres mecanismos intercambiables (conv, attention, bilstm).")
    bullet(doc, "build.py: arma el modelo leyendo la configuración, sin ramas por variante.")
    nota(doc, "REGLA",
         "Un solo camino de código. Si una variante necesita una excepción en train.py, "
         "el control experimental se rompió: la diferencia dejó de estar declarada en "
         "el YAML.")

    paso(doc, "2.3", "configs/{base,conv,attention,recurrence}.yaml",
         estado="HECHO el 11-sep-2026")
    bullet(doc, "Verificado que las tres configuraciones fusionadas difieren solo en el "
                "bloque mecanismo y en su espacio de búsqueda propio.")
    bullet(doc, "base.yaml concentra datos, protocolo y presupuesto.")
    bullet(doc, "Los otros tres difieren únicamente en el bloque de mecanismo.")
    txt(doc, "Los tres archivos puestos lado a lado son la evidencia de que el control "
             "experimental existió. Deben poder mostrarse en la defensa.", italic=True)

    paso(doc, "2.4", "budget.py — nivelación de parámetros",
         estado="HECHO el 10-sep-2026")
    bullet(doc, "Despeja C_mec por búsqueda binaria sobre instanciaciones reales, "
                "nunca con fórmula. Techo 700.000 para la parte comparada; conv "
                "queda en C_mec=130. Cota de dispersión sobre todo el espacio de "
                "Optuna: 5,27%.")
    bullet(doc, "El presupuesto es una restricción del experimento, no un hiperparámetro.")
    bullet(doc, "Optuna propone la forma (lr, dropout, kernels, número de capas); "
                "budget.py despeja el ancho de capa que hace caer el conteo dentro "
                "del presupuesto.")
    bullet(doc, "Ninguna configuración fuera de presupuesto llega a evaluarse.")
    bullet(doc, "La tolerancia se declara: el ancho de capa es entero y no cae exacto.")

    paso(doc, "2.5", "receptive.py — medición del campo receptivo",
         estado="HECHO el 10-sep-2026 · objetivo 4 verificado")
    bullet(doc, "Medición directa por gradiente sobre el modelo real, antes del "
                "pooling: en conv la posición central alcanza 2001 de 2001 bins y "
                "201 de 201, sin huecos. El mecanismo aislado mide RF 511 y 63, "
                "iguales a los analíticos. Mide alcance y cobertura; una prueba "
                "negativa con dilataciones 2·4·8 confirma que detecta gridding.")
    bullet(doc, "Criterio: la variante conv debe cubrir la totalidad de cada vista.")
    nota(doc, "POR QUÉ IMPORTA",
         "En NewWorlds el campo receptivo medido era de 16 de 200 bins, un 8%. Una "
         "variante conv con ese alcance no podría relacionar la caída principal con "
         "la secundaria de una binaria eclipsante, separadas por medio ciclo, y "
         "perdería la comparación por una limitación de diseño y no por el mecanismo.")

    paso(doc, "2.6", "scripts/02_match_budget.py",
         depende="2.4 y 2.5", estado="pendiente")
    bullet(doc, "Instancia las tres variantes, imprime el conteo de parámetros y el "
                "campo receptivo medido, y falla si alguna queda fuera de tolerancia.")
    bullet(doc, "Su salida es material directo para el capítulo de metodología.")

    nota(doc, "CIERRE",
         "02_match_budget.py corre en verde: las tres variantes caen dentro de la "
         "tolerancia declarada, tienen la misma profundidad de extracción, y el campo "
         "receptivo de la variante conv cubre ambas vistas.", VERDE)

    # ============================================================ 7
    doc.add_page_break()
    h1(doc, "FASE 3 — Entrenamiento")

    paso(doc, "3.1", "train.py — una corrida = configuración + semilla",
         estado="HECHO el 11-sep-2026")
    nota(doc, "VERIFICADO",
         "Reproducible bit a bit. Partición materializada en data/raw/particion.csv: "
         "4.653 / 583 / 583, 47,0% de positivos en las tres, cero estrellas "
         "compartidas. A escala completa conv aprende: AUC de validación 0,978 tras "
         "una época con el learning rate sin tunear. No es un resultado, es la "
         "confirmación de que el pipeline funciona. Una época aislada tardó 64 s; "
         "el tiempo real por época queda pendiente de medir en limpio.", VERDE)
    bullet(doc, "Sembrar random, numpy, torch y los workers del DataLoader.")
    bullet(doc, "Escribir metrics.json y config.yaml en la carpeta de la corrida, "
                "y una línea en runs/index.csv.")
    bullet(doc, "Registrar el tiempo por época en metrics.json. Queda solo anotado: "
                "si se usa o no en el análisis se decide más adelante.")
    bullet(doc, "Partición: StratifiedGroupKFold con groups = kepid. Decidido el "
                "10-sep-2026. Todos los KOIs de una estrella caen siempre en la "
                "misma partición.")
    bullet(doc, "pos_weight = (y_train == 0).sum() / (y_train == 1).sum(), calculado "
                "sobre el fold de entrenamiento real. Solo en la pérdida de "
                "entrenamiento, nunca en evaluación.")
    nota(doc, "POR QUÉ AGRUPAR — MEDIDO SOBRE EL CATÁLOGO",
         "1.426 de los KOIs (24,4%) viven en una estrella compartida, y 575 "
         "estrellas aportan más de un KOI (Kepler-90 aporta 7). Con partición "
         "aleatoria por instancia, la esperanza es de 125 de los 586 KOIs del test "
         "contaminados: el 21,4%. La probabilidad de que ninguna estrella quede "
         "partida es 1,5 × 10⁻¹³³. Los KOIs de una misma estrella comparten la "
         "realización del ruido y además los tránsitos unos de otros, porque al "
         "plegar en el período de un TCE los demás siguen en la curva. La fuga "
         "premia la memorización, y las tres variantes memorizan distinto aun con "
         "el mismo presupuesto: parte de la diferencia medida no sería del "
         "mecanismo.")
    nota(doc, "VENTAJA DEL ENTORNO",
         "En CPU, con la semilla fijada, el entrenamiento es bit a bit reproducible "
         "(ya verificado). Para una tesis cuyo argumento es el control experimental, "
         "eso vale más que la velocidad que no se tiene.", VERDE)

    paso(doc, "3.2", "Búsqueda de hiperparámetros por variante",
         estado="EN CURSO · conv completo (60 de 60) · attention y recurrence pendientes")
    bullet(doc, "scripts/04_search.py corre una tanda por invocación y es reanudable: "
                "python scripts/04_search.py --variante conv --ensayos 5. Verificado "
                "que continúa entre tandas sin repetir puntos, que protege el "
                "estudio real y que la poda funciona.")
    nota(doc, "PROTOCOLO NUEVO IMPLEMENTADO — 14-SEP-2026",
         "F1 en las cuatro funciones, 10 rondas de 70/20/10 con los folds guardados en "
         "data/raw/particion.csv, optimizador en la búsqueda (Adam, AdamW, SGD) con "
         "weight decay condicional, TPE multivariado con 30 ensayos al azar, 30 "
         "épocas por ensayo y estudios nuevos {variante}_f1. Verificado sin tocar el "
         "estudio real. Detalle en CONTEXTO.md §5.15.", VERDE)
    nota(doc, "CONV_F1, TANDA 1 — 14-SEP-2026",
         "5 ensayos completos en 194,8 min, sin fallos y sin poda. Mejor F1 de "
         "validación 0,9657 (ensayo #0: Adam, lr 4,43e-3, lote 64; precisión 0,954, "
         "recall 0,978, AUC 0,991). Los cuatro que aprendieron quedan entre 0,959 y "
         "0,966; los tres optimizadores funcionan. Uno divergió (Adam, lr 0,086) y "
         "marcó el piso de F1 del conjunto: 0,639, el de decir planeta a todo. "
         "Detalle en CONTEXTO.md §5.15.", VERDE)
    nota(doc, "CONV_F1 COMPLETO — 15-SEP-2026",
         "60 ensayos en 13 tandas, 20,6 h de cómputo: 19 completos y 41 podados. Mejor "
         "F1 de validación 0,9657 (#0: Adam, lr 4,43e-3, lote 64), pero los cuatro "
         "mejores quedan dentro de un error de diferencia. SGD con lr alto y lote 16 "
         "domina la fase guiada; Adam y AdamW divergen con lr ≥ 0,024. Pendiente: "
         "elegir la configuración de conv, revisar el podador y buscar attention y "
         "recurrence. Detalle en CONTEXTO.md §5.15.", VERDE)
    nota(doc, "TANDA 1 DE CONV — 11-SEP-2026",
         "5 pruebas completas, sin fallos y sin poda (el podador necesita 5 "
         "completas como referencia). AUC de validación entre 0,983 y 0,992; la "
         "mejor es la #3, con 0,9922 (lr 2,5e-3, lote 64). Las pruebas #1 y #2 "
         "seguían mejorando en la época 20. Los tiempos de esta tanda no valen como "
         "medición: el equipo se usó en paralelo. Detalle en CONTEXTO.md §5.12.", VERDE)
    bullet(doc, "Un único archivo sweeps/study.db de Optuna, con un study por variante.")
    bullet(doc, "Idéntico número de pruebas e idénticos rangos para las tres.")
    bullet(doc, "El presupuesto de parámetros queda fuera del espacio de búsqueda.")
    txt(doc, "Cada variante compite en su mejor forma y la equivalencia del esfuerzo de "
             "ajuste queda declarada y es verificable. Es la respuesta anticipada a la "
             "objeción de que alguna variante fue mejor ajustada que las otras.", italic=True)

    paso(doc, "3.3", "Corridas finales con múltiples semillas",
         depende="3.2", estado="pendiente")
    nota(doc, "DECIDIDO EL 14-SEP-2026: VALIDACIÓN CRUZADA Y F1",
         "El experimento final usa validación cruzada con partición 70/20/10: en "
         "cada ronda, 70% es entrenamiento, 20% validación y 10% prueba, de modo que "
         "cada muestra es prueba una vez y las tres variantes rinden el mismo examen "
         "en cada ronda. 5 semillas por ronda. F1 gobierna el objetivo de Optuna, la "
         "época conservada, el early stopping y el scheduler; la búsqueda empieza un "
         "estudio nuevo, con 60 ensayos por variante sobre el reparto de la ronda 1, "
         "y el cruce con la validación cruzada se declara. 10 rondas, 150 corridas "
         "finales. Detalle en CONTEXTO.md §5.15.", VERDE)
    bullet(doc, "runs/<variante>/<fecha>_<etiqueta>/rondaNN/seed<n>/. Nada se sobrescribe.")
    bullet(doc, "sweeps/ es exploración; runs/ es solo el experimento final. No mezclar.")
    bullet(doc, "scripts/03_run_all.py orquesta la tanda completa.")
    nota(doc, "LAS SEMILLAS NO SE TOCAN",
         "El número de semillas no se recorta por ningún motivo. Sin semillas no hay "
         "desviación estándar, y sin desviación estándar la tesis no puede responder su "
         "pregunta: el objetivo 6 es determinar si las diferencias entre variantes "
         "superan la variación atribuible al azar del entrenamiento. Si en algún momento "
         "hay que reducir el alcance del experimento, se reduce el número de pruebas de "
         "la búsqueda, nunca el número de semillas.")

    nota(doc, "CIERRE",
         "runs/index.csv tiene una línea por corrida, cada una rastreable hasta la "
         "configuración que la produjo, y runs/final/ contiene los pesos definitivos.", VERDE)

    # ============================================================ 8
    doc.add_page_break()
    h1(doc, "FASE 4 — Análisis")

    paso(doc, "4.1", "analysis/aggregate.py", depende="3.3", estado="pendiente")
    bullet(doc, "Media y desviación estándar de AUC-ROC, precisión, recall y F1 por variante.")

    paso(doc, "4.2", "analysis/significance.py", depende="4.1", estado="pendiente")
    bullet(doc, "Contraste contra la variación entre corridas: una diferencia solo cuenta "
                "si la supera.")
    nota(doc, "LA VARA",
         "En NewWorlds la variación entre corridas fue de ±0,004 de AUC. "
         "Hernàndez-Carnerero et al. reportan una diferencia de 0,0011 frente a "
         "AstroNet, siete veces menor que sus propias desviaciones estándar. Un "
         "resultado de este tipo es un hallazgo publicable de la tesis, no un fracaso: "
         "el objetivo 6 es determinar si las diferencias superan el ruido, y la "
         "respuesta puede ser que no.")

    paso(doc, "4.3", "analysis/errors.py", depende="4.1", estado="pendiente")
    bullet(doc, "Errores por período orbital, profundidad del tránsito, radio planetario "
                "y relación señal-ruido.")
    bullet(doc, "Las cuatro variables ya están en el catálogo: koi_period, koi_depth, "
                "koi_prad y koi_model_snr.")
    bullet(doc, "La pregunta es si las tres variantes fallan en los mismos casos o en "
                "casos distintos. Si fallan en los mismos, la diferencia de mecanismo "
                "importa aún menos de lo que digan las métricas agregadas.")

    # ============================================================ 9
    doc.add_page_break()
    h1(doc, "FASE 5 — Escritura")
    bullet(doc, "El capítulo de metodología puede escribirse durante la fase 2: la "
                "salida de 02_match_budget.py es su material.")
    bullet(doc, "Hernàndez-Carnerero et al. (2025) se cita de forma central: es el "
                "antecedente crítico y define el hueco que llena esta tesis.")
    bullet(doc, "Documentar los resultados sean positivos o negativos, y derivar "
                "recomendaciones de diseño (objetivo 8).")
    bullet(doc, "Mantener la bitácora de ideas descartadas, con su justificación.")
    nota(doc, "POSIBLE AGREGADO FUTURO",
         "Si se completan todos los pasos: un segundo conjunto de datos con todos "
         "los falsos positivos como negativos, incluidos los de centroide y "
         "efeméride, sin borrar el actual. Positivos, solo confirmados. Postergado "
         "el 14-sep-2026. Detalle en CONTEXTO.md §6.10.")

    # ============================================================ 10
    doc.add_page_break()
    h1(doc, "8. Decisiones pendientes")
    txt(doc, "No son trabajo de programación. Cada una bloquea código que no puede "
             "escribirse antes de resolverla.")

    h2(doc, "Fase 1 — ninguna. La fase está cerrada")
    txt(doc, "Ventana local k = 4 duraciones a cada lado; normalización por mediana y "
             "mínimo absoluto, cada vista por separado; bins vacíos con la mediana "
             "global de la curva; ventana envolvente recortada a ±P/2. Los cuatro "
             "criterios son los de AstroNet, verificados contra su código fuente. "
             "fold.py corrió el 10 de septiembre de 2026.", italic=True)

    h2(doc, "Bloquean la fase 2")
    check(doc, "Inicialización del sesgo de la puerta de olvido del LSTM. Medido: "
               "con pesos iniciales el gradiente del BiLSTM decae ×0,65 por paso, y "
               "entre un eclipse primario y el secundario (250 pasos) vale ~1e-49. "
               "Fijar el sesgo en 1 (Jozefowicz et al. 2015) lo reduciría sin "
               "eliminarlo; la alternativa es dejar que el entrenamiento lo "
               "resuelva, como hizo HC2025.")

    h2(doc, "Bloquean la fase 3")
    txt(doc, "Resuelto el 11 de septiembre de 2026: se confirmaron los valores de "
             "protocolo tomados de NewWorlds —Adam, partición 80/10/10, selección por "
             "mejor AUC de validación, ReduceLROnPlateau con paciencia 5, clipping 1,0 "
             "y early stopping con paciencia 10— y cinco semillas por variante. La "
             "búsqueda entrena con la semilla 0 en todas las pruebas.",
        italic=True)
    txt(doc, "Resuelto el 14 de septiembre de 2026: 60 ensayos de Optuna por "
             "variante, idéntico en las tres.", italic=True)
    txt(doc, "Resuelto el 14 de septiembre de 2026: F1 como métrica principal en las "
             "cuatro funciones, estudio de Optuna nuevo, validación cruzada con "
             "partición 70/20/10 y 5 semillas por ronda, y el cruce entre la búsqueda "
             "y la validación cruzada se declara.", italic=True)
    txt(doc, "Resuelto el 14 de septiembre de 2026: 10 rondas, con prueba de un fold "
             "y validación de los dos siguientes; la búsqueda usa el reparto de la "
             "ronda 1. A los intentos de Optuna se les llama ensayos.", italic=True)
    txt(doc, "Espacio de búsqueda revisado el 14 de septiembre de 2026: learning rate "
             "entre 1e-4 y 1e-1; el optimizador pasa a ser hiperparámetro (Adam, "
             "AdamW o SGD con momentum 0,9 y Nesterov); AdamW con weight decay propio "
             "entre 1e-5 y 1e-1; muestreador multivariado; 30 épocas por ensayo y 50 "
             "en el experimento final.", italic=True)
    txt(doc, "Resuelto el 14 de septiembre de 2026: 30 ensayos al azar antes de que el "
             "muestreador se guíe por el historial.", italic=True)
    txt(doc, "Resuelto el 14 de septiembre de 2026: 60 ensayos por variante, 30 al azar "
             "y 30 guiados.", italic=True)
    txt(doc, "Resuelto el 16 de septiembre de 2026: el podador de mediana se envuelve "
             "en paciencia 3 y arranca con 10 ensayos completos de referencia, de modo que solo corta si el ensayo ademas lleva 3 epocas "
             "sin mejorar. Simulado sobre los 41 podados: sobrevivirian 25, con un costo "
             "de hasta +12,7 h por variante.", italic=True)
    check(doc, "Si se agrega aumento de datos como regularizacion: ruido gaussiano y "
               "desplazamiento circular, como en NewWorlds.")
    check(doc, "Si se usa ensemble. Hernàndez-Carnerero promedia 10 modelos por "
               "configuración; hacerlo multiplicaría el costo por diez.")
    txt(doc, "Resuelto el 10 de septiembre de 2026: el esquema de partición es "
             "StratifiedGroupKFold agrupando por kepid, y pos_weight se calcula sobre "
             "el fold de entrenamiento real.", italic=True)

    h2(doc, "Bloquean la fase 4")
    check(doc, "Qué prueba estadística se usa para contrastar contra el ruido.")

    # ============================================================ 11
    doc.add_page_break()
    h1(doc, "9. Riesgos")
    tabla(doc,
          ["Riesgo", "Mitigación"],
          [["OneDrive ya renombró archivos en conflicto una vez, agregando el nombre "
            "del equipo",
            "Mitigado: el trabajo está en GitHub desde el 9-sep-2026"],
           ["Sin GPU: tres variantes por búsqueda por semillas, todo en CPU",
            "Si hay que reducir el alcance, se recorta el número de pruebas de la "
            "búsqueda, nunca el número de semillas"],
           ["La atención no escala a 2001 pasos: 16.000 pasos ya no alcanzan en memoria",
            "Comprimir con la etapa convolucional compartida, como hace ExoNet"],
           ["Los DVT viven en un disco externo que puede no estar conectado",
            "data/folded/ pesa ~51 MB: una vez corrido fold.py, el experimento "
            "no depende del externo"],
           ["Corrupción observada tras ~1.620 iteraciones en corridas largas",
            "Lotes en procesos frescos, como ya hace dv_download.py"],
           ["Entrega en diciembre de 2026 con la fase 2 aún sin empezar",
            "Avanzar la fase 2 en paralelo a la descarga, no después"]],
          [3.2, 3.3])

    # ============================================================ 12
    doc.add_page_break()
    h1(doc, "10. Trazabilidad hacia la propuesta inscrita")
    txt(doc, "Cada objetivo específico, y dónde se cumple.")
    tabla(doc,
          ["Objetivo específico", "Dónde"],
          [["1. Construir el conjunto desde los productos DV, vinculando por TCE",
            "Fase 1 (koi_tce.py hecho, fold.py pendiente)"],
           ["2. Cada mecanismo aplicado a la curva completa, vista global y local",
            "Pasos 2.1 y 2.2"],
           ["3. Igualar parámetros entrenables y profundidad de extracción",
            "Paso 2.4 (budget.py), verificado en 2.6"],
           ["4. Campo receptivo de la variante conv, verificado por medición directa",
            "Paso 2.5 (receptive.py), verificado en 2.6"],
           ["5. Entrenar con datos y particiones idénticos, varias semillas, "
            "media y desviación estándar",
            "Pasos 3.1 y 3.3; agregación en 4.1"],
           ["6. Determinar si las diferencias superan el azar del entrenamiento",
            "Paso 4.2 (significance.py)"],
           ["7. Analizar errores por período, profundidad, radio y SNR",
            "Paso 4.3 (errors.py)"],
           ["8. Documentar resultados y derivar recomendaciones de diseño",
            "Fase 5"]],
          [3.6, 2.9])

    # ============================================================ 13
    h1(doc, "11. El siguiente paso")
    txt(doc, "Al 10 de septiembre de 2026 las fases 0 y 1 están cerradas y las "
             "decisiones de la fase 3 están tomadas. Queda un solo frente:")
    bullet(doc, "Definir la estructura de las tres redes (paso 2.1). Es lo único que "
                "no puede delegarse ni paralelizarse, y es lo que tiene tres módulos "
                "y cuatro configuraciones esperando. De sus cinco decisiones ya está "
                "tomada la del punto de inserción; la siguiente es qué constituye el "
                "mecanismo en la variante conv, que es la que determina si se cumple "
                "el objetivo 4.")
    bullet(doc, "Queda además el paso 0.3, rellenar README.md y pyproject.toml, que "
                "no bloquea nada pero sigue pendiente.")

    # ---- salida ----
    salida = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "hoja_de_ruta.docx")
    doc.save(salida)
    print(f"escrito: {salida}")


if __name__ == "__main__":
    main()
