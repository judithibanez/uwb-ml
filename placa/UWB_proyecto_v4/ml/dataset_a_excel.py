"""
Convierte dataset_ml.csv en un Excel facil de leer: tabla con filtros, columnas fijas, colores por etiqueta, diccionario y resumen.

Uso:   python dataset_a_excel.py [dataset_ml.csv] [salida.xlsx]
Necesita: pip install pandas openpyxl
"""
import sys
import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule, ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

def convertir(entrada, salida):
    df = pd.read_csv(entrada)

    F = "Arial"; base = Font(name=F, size=10); neg = Font(name=F, size=10, bold=True)
    cab = Font(name=F, size=10, bold=True, color="FFFFFF"); relleno_cab = PatternFill("solid", fgColor="1F3864")
    fino = Side(style="thin", color="D9D9D9"); caja = Border(left=fino, right=fino, top=fino, bottom=fino)
    centro = Alignment(horizontal="center", vertical="center", wrap_text=True)

    DICC = {
     "sesion": ("Carpeta de la grabación de la que sale la fila", "texto"),
     "t_s": ("Segundo de la sesión (desde que arranca el detector); la fila usa los 2 s anteriores", "s"),
     "etiqueta": ("Lo que había en ese momento (provisional: NADIE, PERSONA o DUDOSO)", "texto"),
     "energia_cerca_db": ("Cuánto se mueve la señal hasta ~1,5 m del radar", "dB"),
     "energia_lejos_db": ("Cuánto se mueve la señal entre ~1,5 y 3,6 m", "dB"),
     "pico_residuo_db": ("Altura del pico de la CIR (potencia del residuo, como en la gráfica en vivo). Debería bajar si la persona está detrás del radar", "dB"),
 "tap_pico_residuo_m": ("Distancia a la que está ese pico", "m"),
 "tap_fuerte_m": ("Distancia donde la señal varía más", "m"),
     "coherencia_RX": ("Parecido entre las dos antenas: cerca de 1 = algo real, cerca de 0 = ruido", "0 a 1"),
     "dif_fase_RX_grados": ("Diferencia de fase entre las dos antenas (pista del ángulo)", "grados"),
     "ratio_potencia_RX_db": ("Cociente de potencia entre las dos antenas", "dB"),
     "score_medio": ("Score medio del detector en la ventana (más alto = más seguro de que hay alguien)", "sin unidad"),
     "score_max": ("Score máximo del detector en la ventana", "sin unidad"),
     "detector_presente": ("Fracción de la ventana en que el detector decía que había presencia", "0 a 1"),
     "dist_detector_m": ("Distancia que da el detector; -1 = no ve a nadie", "m"),
     "dist_std_m": ("Cuánto fluctúa esa distancia dentro de la ventana", "m"),
     "pendiente_m_s": ("Velocidad: negativo = se acerca, positivo = se aleja", "m/s"),
    }
    FORMATO = {"t_s": "0.0", "tap_fuerte_m": "0.00", "coherencia_RX": "0.00", "dif_fase_RX_grados": "0", "detector_presente": "0.00",
               "dist_detector_m": "0.00", "dist_std_m": "0.00", "pendiente_m_s": "0.00"}
    ANCHO = {"sesion": 22, "t_s": 8, "etiqueta": 12}

    wb = Workbook(); ws = wb.active; ws.title = "Dataset"
    for j, c in enumerate(df.columns, 1):
        x = ws.cell(row=1, column=j, value=c); x.font = cab; x.fill = relleno_cab; x.alignment = centro; x.border = caja
        ws.column_dimensions[get_column_letter(j)].width = ANCHO.get(c, 21)
    for i, fila in enumerate(df.itertuples(index=False), 2):
        for j, v in enumerate(fila, 1):
            x = ws.cell(row=i, column=j, value=v.item() if hasattr(v, "item") else v)
            x.font = base; x.border = caja
            nf = FORMATO.get(df.columns[j - 1], "0.0" if isinstance(v, float) else None)
            if nf: x.number_format = nf
            if j > 1: x.alignment = Alignment(horizontal="center")
    n = len(df) + 1
    ws.row_dimensions[1].height = 34; ws.freeze_panes = "D2"; ws.auto_filter.ref = f"A1:{get_column_letter(len(df.columns))}{n}"
    for texto, color in (("PERSONA", "C6EFCE"), ("NADIE", "E7E6E6"), ("DUDOSO", "FFEB9C")):
        ws.conditional_formatting.add(f"C2:C{n}", FormulaRule(formula=[f'$C2="{texto}"'], fill=PatternFill("solid", bgColor=color)))
    col = list(df.columns).index("coherencia_RX") + 1
    L = get_column_letter(col)
    ws.conditional_formatting.add(f"{L}2:{L}{n}", ColorScaleRule(start_type="num", start_value=0, start_color="FFFFFF", end_type="num", end_value=1, end_color="63BE7B"))

    dd = wb.create_sheet("Diccionario")
    for j, h in enumerate(["Columna", "Qué es", "Unidad"], 1):
        x = dd.cell(row=1, column=j, value=h); x.font = cab; x.fill = relleno_cab; x.alignment = centro; x.border = caja
    for i, c in enumerate(df.columns, 2):
        desc, uni = DICC.get(c, ("", ""))
        for j, v in enumerate([c, desc, uni], 1):
            x = dd.cell(row=i, column=j, value=v); x.font = neg if j == 1 else base; x.border = caja; x.alignment = Alignment(wrap_text=True, vertical="top")
    dd.column_dimensions["A"].width = 24; dd.column_dimensions["B"].width = 80; dd.column_dimensions["C"].width = 12

    rs = wb.create_sheet("Resumen")
    rs["A1"] = "Filas por sesión y etiqueta"; rs["A1"].font = Font(name=F, size=13, bold=True)
    etiquetas = sorted(df["etiqueta"].unique()); sesiones = sorted(df["sesion"].unique())
    for j, h in enumerate(["Sesión"] + etiquetas + ["Total"], 1):
        x = rs.cell(row=3, column=j, value=h); x.font = cab; x.fill = relleno_cab; x.alignment = centro; x.border = caja
    rg = lambda c: f"Dataset!${get_column_letter(list(df.columns).index(c) + 1)}$2:${get_column_letter(list(df.columns).index(c) + 1)}${n}"
    for i, s in enumerate(sesiones, 4):
        rs.cell(row=i, column=1, value=s).font = neg
        for j, e in enumerate(etiquetas, 2):
            rs.cell(row=i, column=j, value=f'=COUNTIFS({rg("sesion")},$A{i},{rg("etiqueta")},{get_column_letter(j)}$3)').font = base
        rs.cell(row=i, column=len(etiquetas) + 2, value=f"=SUM(B{i}:{get_column_letter(len(etiquetas) + 1)}{i})").font = neg
    t = 4 + len(sesiones)
    rs.cell(row=t, column=1, value="Total").font = neg
    for j in range(2, len(etiquetas) + 3):
        rs.cell(row=t, column=j, value=f"=SUM({get_column_letter(j)}4:{get_column_letter(j)}{t - 1})").font = neg
    for i in range(3, t + 1):
        for j in range(1, len(etiquetas) + 3):
            rs.cell(row=i, column=j).border = caja
            if j > 1: rs.cell(row=i, column=j).alignment = Alignment(horizontal="center")
    rs.column_dimensions["A"].width = 24
    wb.save(salida)
    print(f"{len(df)} filas -> {salida}")


if __name__ == "__main__":
    convertir(sys.argv[1] if len(sys.argv) > 1 else "dataset_ml.csv", sys.argv[2] if len(sys.argv) > 2 else "dataset_ml.xlsx")
