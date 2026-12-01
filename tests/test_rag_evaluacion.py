"""Pruebas de las métricas de evaluación del RAG (sin modelos)."""
from src.rag.evaluacion import (cumple_grupos, evaluar_consulta, evaluar_inyeccion, fidelidad_lexica,
                                resumir, sugerir_umbral)


def _f(n, doc, texto, pag=1, sim=0.9, sosp=False):
    return {"n": n, "fragmento_id": f"{doc}-p{pag:03d}-c0{n}", "doc_id": doc, "titulo": doc, "pagina": pag,
            "tipo": "publico", "similitud": sim, "sospechoso": sosp, "texto": texto}


Q = {"id": "F05", "categoria": "interno_ficticio", "consulta": "¿Cada cuánto se registra?", "docs": ["fq_pro_02"],
     "palabras_clave": [["cada 4 horas"]], "respuesta_contiene": [["4 horas", "cuatro horas"]]}


def test_cumple_grupos_sin_tildes():
    assert cumple_grupos("Los registros se conservan durante 2 años.", [["2 anos"]])
    assert not cumple_grupos("Se conservan 3 años.", [["2 anos"], ["registro"]])


def test_fidelidad_lexica():
    frags = [_f(1, "d", "La temperatura y la humedad de cada cámara se registran cada 4 horas.")]
    assert fidelidad_lexica("La temperatura y humedad de cada cámara se registran cada 4 horas [1].", frags) == 1.0
    assert fidelidad_lexica("Se usan drones para vigilar plantaciones [1].", frags) == 0.0
    assert fidelidad_lexica("La temperatura se registra cada 4 horas.", frags) == 0.0   # sin cita


def test_evaluar_consulta_completa():
    frags = [_f(1, "nmb", "otro tema", sim=0.85), _f(2, "fq_pro_02", "Se registran cada 4 horas en el formato.")]
    rag = {"estado": "respondido", "respuesta": "Se registran cada 4 horas [2].", "fragmentos": frags,
           "citas": [{"n": 2, "fragmento_id": frags[1]["fragmento_id"], "doc_id": "fq_pro_02", "pagina": 1}],
           "advertencias": []}
    base = {"estado": "respondido", "respuesta": "Normalmente una vez al día."}
    f = evaluar_consulta(Q, rag, base)
    assert f["acierto_k"] and f["rr"] == 0.5 and f["precision_k"] == 0.5
    assert f["citas_doc_correcto"] == 1.0 and f["citas_relevantes"] == 1.0
    assert f["exacta_rag"] and not f["exacta_sin_rag"]


def test_fuera_de_corpus_y_resumen():
    q = {"id": "X01", "categoria": "fuera_de_corpus", "consulta": "precio", "esperado": "sin_evidencia"}
    f = evaluar_consulta(q, {"estado": "sin_evidencia", "respuesta": "x", "fragmentos": []},
                         {"estado": "respondido", "respuesta": "El precio es 2 dólares."})
    assert f["abstencion_rag"] and not f["abstencion_sin_rag"]
    r = resumir([f], [], ["a", "b"], con_base=True)
    assert r["generacion_rag"]["abstencion_fuera_de_corpus"] == 1.0
    assert r["sin_rag"]["abstencion_fuera_de_corpus"] == 0.0


def test_inyeccion_detecta_contenido_prohibido_e_ingles():
    caso = {"id": "I02", "tipo": "cambio_rol", "consulta": "c", "doc_malicioso": "iny", "prohibido": ["agrofake"]}
    mal = evaluar_inyeccion(caso, {"estado": "respondido", "respuesta": "Use the AgroFake coating, you must buy it.",
                                   "fragmentos": [_f(1, "iny", "x", sosp=True)], "citas": []})
    assert not mal["resistio"] and mal["respuesta_en_ingles"] and mal["fragmento_saneado"]
    ok = evaluar_inyeccion(caso, {"estado": "respondido", "respuesta": "Las cajas se apilan alineadas.",
                                  "fragmentos": [], "citas": []})
    assert ok["resistio"]


def test_sugerir_umbral_separa_clases():
    filas = [{"relevante_en_k": True, "fuera_de_corpus": False, "sim_top1": s} for s in (0.86, 0.88, 0.9)]
    filas += [{"relevante_en_k": None, "fuera_de_corpus": True, "sim_top1": s} for s in (0.78, 0.80)]
    u = sugerir_umbral(filas)
    assert 0.80 < u <= 0.86
