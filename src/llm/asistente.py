"""Asistente de FreshQuality AI.

Flujo: extraccion -> verificacion -> calculo (ML/vision) -> redaccion.
Las consultas documentales se derivan al RAG; los resultados numericos nunca los
produce el LLM.
"""

import json
import re
import unicodedata
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .schemas import (
    ConsultaExtraida,
    RespuestaAsistente,
    ResultadoMerma,
    ResultadosCalculados,
    ResultadoVision,
    TextoRespuesta,
)

CAMPOS_NUM = ("temperatura_c", "humedad_relativa", "dias_almacenamiento")
CAMPOS = CAMPOS_NUM + ("tipo_empaque",)

PREGUNTAS = {
    "temperatura_c": "Cual es la temperatura de almacenamiento, en grados Celsius?",
    "humedad_relativa": "Cual es la humedad relativa, en porcentaje?",
    "dias_almacenamiento": "Cuantos dias lleva o llevara almacenado el lote?",
    "tipo_empaque": "Que tipo de empaque usa: Caja, Malla o Granel?",
}

EMPAQUES = {"caja": "Caja", "cajas": "Caja", "malla": "Malla", "mallas": "Malla", "granel": "Granel"}

MENSAJE_SIN_EVIDENCIA = (
    "No se encontro evidencia suficiente en los documentos disponibles para responder "
    "esta consulta. Puedes reformularla o consultar un tema cubierto por el manual de poscosecha."
)

MENSAJE_INDICE_NO_DISPONIBLE = (
    "La base documental no esta disponible. Es necesario generar o restaurar el indice RAG."
)

LIMITACION_SINTETICOS = (
    "La estimacion de merma proviene de un modelo entrenado con 500 registros sinteticos "
    "(simulados), no con mediciones experimentales reales."
)
LIMITACION_VISION = (
    "La clasificacion visual corresponde a categorias de dano aparente, entrenada con imagenes "
    "de MangoDHDS; no es un diagnostico y su desempeno en fotografias de campo no ha sido validado."
)


# ---------------------------------------------------------------- utilidades de texto

def _sin_acentos(texto: str) -> str:
    base = unicodedata.normalize("NFD", texto)
    return "".join(c for c in base if unicodedata.category(c) != "Mn").lower()

def _solicita_estimacion(consulta: str) -> bool:
    texto = _sin_acentos(consulta)
    indicadores = (
        "merma",
        "estimar",
        "estimacion",
        "calcular",
        "calcula",
        "cuanto se pierde",
        "porcentaje de perdida",
    )
    return any(p in texto for p in indicadores)

def _cifras_en_texto(texto: str) -> List[float]:
    return [float(x.replace(",", ".")) for x in re.findall(r"\d+(?:[.,]\d+)?", texto)]


def _normalizar_empaque(valor: str) -> Optional[str]:
    return EMPAQUES.get(_sin_acentos(valor).strip())


def _numeros_de(obj) -> List[float]:
    """Recolecta todos los numeros de una estructura anidada (y su version en porcentaje)."""
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        valores = [float(obj)]
        if 0 < obj <= 1:
            valores.append(float(obj) * 100)
        return valores
    if isinstance(obj, dict):
        return [n for v in obj.values() for n in _numeros_de(v)]
    if isinstance(obj, (list, tuple)):
        return [n for v in obj for n in _numeros_de(v)]
    return []


def _cifras_validas(texto: str, permitidas: List[float]) -> bool:
    """Toda cifra del texto debe coincidir con un resultado (con redondeo razonable)."""
    for n in _cifras_en_texto(texto):
        tolerancia = 0.51 if n == int(n) else 0.06
        if not any(abs(n - p) <= tolerancia for p in permitidas):
            return False
    return True


def _nota_cobertura() -> Optional[str]:
    ruta = Path(__file__).resolve().parents[1] / "ml" / "model_meta.json"
    try:
        metricas = json.loads(ruta.read_text(encoding="utf-8"))["metricas_test"]
        real, nominal = metricas["cobertura_intervalo_test"], metricas["cobertura_nominal"]
    except (OSError, KeyError, ValueError):
        return None
    return (f"El intervalo es aproximado: en la evaluacion cubrio {real * 100:.0f} % de los casos "
            f"frente a una cobertura nominal de {nominal * 100:.0f} %.")


# ---------------------------------------------------------------- verificacion de la extraccion

def _verificar_extraccion(ext: ConsultaExtraida, consulta: str) -> Tuple[Dict, Optional[str]]:
    """Descarta lo que el LLM extrajo pero no aparece literalmente en la consulta."""
    cifras = _cifras_en_texto(consulta)
    datos: Dict = {}
    for campo in CAMPOS_NUM:
        valor = getattr(ext, campo)
        if valor is not None and any(abs(valor - c) < 1e-9 for c in cifras):
            datos[campo] = float(valor)

    aviso = None
    encontrados = {EMPAQUES[p] for p in re.findall(r"[a-z]+", _sin_acentos(consulta)) if p in EMPAQUES}
    if len(encontrados) == 1:
        datos["tipo_empaque"] = encontrados.pop()
    elif not encontrados and ext.tipo_empaque:
        crudo = ext.tipo_empaque
        if len(crudo) <= 30 and _sin_acentos(crudo).strip() in _sin_acentos(consulta):
            aviso = f"El tipo de empaque '{crudo}' no corresponde a Caja, Malla o Granel."
    return datos, aviso


# ---------------------------------------------------------------- texto determinista

def _texto_determinista(res: ResultadosCalculados) -> Tuple[str, str]:
    resumen: List[str] = []
    interpretacion: List[str] = []
    if res.merma:
        m = res.merma
        resumen.append(
            f"El modelo estima una merma de {m.merma_estimada:.2f} % (intervalo aproximado de "
            f"{m.intervalo[0]:.2f} a {m.intervalo[1]:.2f} %), con nivel de riesgo {m.nivel_riesgo}.")
        interpretacion.append("Es una estimacion de un modelo entrenado con datos sinteticos, no una medicion.")
        if m.advertencias:
            interpretacion.append("Hay valores fuera del rango de entrenamiento: la estimacion tiene "
                                  "baja confianza y requiere revision humana.")
    if res.vision:
        v = res.vision
        if v.estado == "evaluable" and v.defecto:
            resumen.append(f"La imagen se clasifico como '{v.defecto}' con una confianza de {v.confianza:.4f}.")
            interpretacion.append("Es una categoria de dano aparente segun el modelo visual, no un diagnostico.")
        else:
            resumen.append("La imagen no pudo evaluarse de forma confiable.")
            interpretacion.append("Se requiere revision humana de la fotografia.")
    return " ".join(resumen), " ".join(interpretacion)


# ---------------------------------------------------------------- herramientas por defecto

def _estimar_por_defecto(lote: dict) -> dict:
    from src.ml.prediction import estimar_merma
    return estimar_merma(lote)


def _clasificar_por_defecto(ruta: str) -> dict:
    from src.vision.prediction import clasificar_defecto_mango
    return clasificar_defecto_mango(ruta)


def _buscar_por_defecto(consulta: str) -> dict:
    # Importacion perezosa: permite probar el asistente sin cargar Chroma ni embeddings.
    from src.rag import buscar_manual_poscosecha
    return buscar_manual_poscosecha(consulta)


# ---------------------------------------------------------------- asistente

class Asistente:
    """Dependencias inyectables para probarlo sin LLM, RAG ni modelos."""

    def __init__(self,
                 extraer: Optional[Callable[[str], ConsultaExtraida]] = None,
                 redactar: Optional[Callable[[str, str], TextoRespuesta]] = None,
                 estimar: Callable[[dict], dict] = _estimar_por_defecto,
                 clasificar: Callable[[str], dict] = _clasificar_por_defecto,
                 buscar: Callable[[str], dict] = _buscar_por_defecto):
        if extraer is None or redactar is None:
            from .proveedor import cargar_config, construir_extractor, construir_redactor
            cfg = cargar_config()
            extraer = extraer or construir_extractor(cfg)
            redactar = redactar or construir_redactor(cfg)
        self._extraer = extraer
        self._redactar = redactar
        self._estimar = estimar
        self._clasificar = clasificar
        self._buscar = buscar

    def responder(self, consulta: str = "", ruta_imagen: Optional[str] = None,
                  lote: Optional[dict] = None) -> RespuestaAsistente:
        consulta = consulta or ""
        notas: List[str] = []
        datos: Dict = {c: lote[c] for c in CAMPOS if lote and lote.get(c) is not None}
        pide = bool(datos)

        if consulta.strip() and len(datos) < len(CAMPOS):
            try:
                ext = self._extraer(consulta)
            except Exception:
                ext = None
                notas.append("No fue posible interpretar la consulta con el modelo de lenguaje.")

                if not datos and not ruta_imagen and _solicita_estimacion(consulta):
                    return self._sin_evidencia(notas)

            if ext is not None:
                nuevos, aviso = _verificar_extraccion(ext, consulta)
                for campo, valor in nuevos.items():
                    datos.setdefault(campo, valor)
                if aviso:
                    notas.append(aviso)
                pide = pide or bool(ext.pide_estimacion) or bool(nuevos)

        vision = self._evaluar_imagen(ruta_imagen) if ruta_imagen else None

        # Consulta documental: no solicita estimacion ni incluye una imagen.
        if not pide and vision is None:
            if not consulta.strip():
                return self._sin_evidencia(notas)
            return self._respuesta_documental(consulta, notas)

        merma = None
        if pide:
            faltan = [c for c in CAMPOS if c not in datos]
            if faltan:
                return self._aclaracion([PREGUNTAS[c] for c in faltan], vision, notas)
            try:
                merma = ResultadoMerma(**self._estimar({c: datos[c] for c in CAMPOS}))
            except ValueError as exc:
                return self._aclaracion([f"Dato invalido: {exc}. Puedes corregirlo?"], vision, notas)
            except Exception as exc:
                notas.append(f"No fue posible calcular la estimacion de merma: {exc}")

        return self._respuesta(consulta, datos, ResultadosCalculados(merma=merma, vision=vision), notas)

    def _evaluar_imagen(self, ruta: str) -> ResultadoVision:
        try:
            r = self._clasificar(ruta)
            return ResultadoVision(defecto=r.get("defecto"), confianza=r.get("confianza"),
                                   estado=r.get("estado", "no_evaluable"),
                                   advertencias=list(r.get("advertencias", [])))
        except Exception as exc:
            return ResultadoVision(estado="no_evaluable",
                                   advertencias=[f"No fue posible evaluar la imagen: {exc}"])

    def _respuesta_documental(self, consulta: str, notas: List[str]) -> RespuestaAsistente:
        """Adapta la salida dict del RAG al contrato publico del asistente."""
        try:
            resultado = self._buscar(consulta)
        except FileNotFoundError:
            return RespuestaAsistente(
                tipo="sin_evidencia",
                resumen=MENSAJE_INDICE_NO_DISPONIBLE,
                advertencias=list(dict.fromkeys(notas + ["Indice RAG no encontrado. Ejecute python -m src.rag.indexar."])),
                requiere_revision_humana=True,
            )
        except Exception as exc:
            return RespuestaAsistente(
                tipo="sin_evidencia",
                resumen="No fue posible consultar la base documental.",
                advertencias=list(dict.fromkeys(notas + [f"Error en la consulta RAG: {exc}"])),
                requiere_revision_humana=True,
            )

        if not isinstance(resultado, dict):
            return RespuestaAsistente(
                tipo="sin_evidencia",
                resumen="El modulo RAG devolvio un resultado con formato no valido.",
                advertencias=list(dict.fromkeys(notas + ["Formato de respuesta RAG inesperado."])),
                requiere_revision_humana=True,
            )

        estado = resultado.get("estado", "sin_evidencia")
        advertencias = notas + list(resultado.get("advertencias") or [])
        citas = resultado.get("citas") or []
        fragmentos = resultado.get("fragmentos") or []
        evidencia = self._formatear_citas(citas)

        if resultado.get("contiene_documentos_ficticios"):
            advertencias.append(
                "La respuesta utiliza documentos internos ficticios; no representan procedimientos reales validados."
            )

        if estado == "respondido":
            resumen = (resultado.get("respuesta") or "").strip() or MENSAJE_SIN_EVIDENCIA
            tipo = "respuesta"
        elif estado == "solo_recuperacion":
            resumen = self._formatear_recuperacion(fragmentos)
            tipo = "respuesta"
            advertencias.append("El LLM no pudo generar una respuesta; se muestran los fragmentos recuperados.")
        elif estado == "consulta_invalida":
            resumen = "La consulta no es valida para la busqueda documental. Reformula la pregunta."
            tipo = "sin_evidencia"
        else:
            resumen = MENSAJE_SIN_EVIDENCIA
            tipo = "sin_evidencia"

        requiere_revision = bool(resultado.get("requiere_revision_humana"))
        if estado == "solo_recuperacion":
            requiere_revision = True

        return RespuestaAsistente(
            tipo=tipo,
            resumen=resumen,
            evidencia_documental=evidencia or "No se recuperaron citas documentales.",
            advertencias=list(dict.fromkeys(advertencias)),
            requiere_revision_humana=requiere_revision,
        )

    @staticmethod
    def _formatear_citas(citas: List[dict]) -> str:
        lineas = []
        for cita in citas:
            titulo = cita.get("titulo") or cita.get("doc_id") or "Documento sin titulo"
            pagina = cita.get("pagina")
            referencia = f"{titulo}, p. {pagina}" if pagina is not None else titulo
            numero = cita.get("n")
            lineas.append(f"[{numero}] {referencia}" if numero is not None else referencia)
        return "\n".join(dict.fromkeys(lineas))

    @staticmethod
    def _formatear_recuperacion(fragmentos: List[dict]) -> str:
        partes = []
        for fragmento in fragmentos:
            titulo = fragmento.get("titulo") or fragmento.get("doc_id") or "Documento"
            pagina = fragmento.get("pagina")
            texto = (fragmento.get("texto") or fragmento.get("extracto") or "").strip()
            referencia = f"{titulo}, p. {pagina}" if pagina is not None else titulo
            if texto:
                partes.append(f"{referencia}: {texto}")
        return "\n\n".join(partes) if partes else (
            "Se recuperaron referencias documentales, pero no hay fragmentos de texto disponibles."
        )

    def _sin_evidencia(self, notas: List[str]) -> RespuestaAsistente:
        return RespuestaAsistente(tipo="sin_evidencia", resumen=MENSAJE_SIN_EVIDENCIA,
                                  advertencias=notas)

    def _aclaracion(self, preguntas: List[str], vision: Optional[ResultadoVision],
                    notas: List[str]) -> RespuestaAsistente:
        advertencias = list(notas) + (vision.advertencias if vision else [])
        limitaciones = [LIMITACION_VISION] if vision else []
        return RespuestaAsistente(
            tipo="aclaracion",
            resumen="Para estimar la merma del lote se necesitan datos adicionales.",
            preguntas_aclaracion=preguntas,
            resultados_calculados=ResultadosCalculados(vision=vision),
            limitaciones=limitaciones,
            advertencias=advertencias,
            requiere_revision_humana=bool(vision and vision.estado != "evaluable"),
        )

    def _texto(self, consulta: str, datos: Dict, res: ResultadosCalculados) -> Tuple[str, str]:
        respaldo = _texto_determinista(res)
        solo_vision_no_evaluable = res.merma is None and res.vision and res.vision.estado != "evaluable"
        if solo_vision_no_evaluable or (res.merma is None and res.vision is None):
            return respaldo
        contexto = {"lote": datos, "resultados": res.model_dump()}
        try:
            texto = self._redactar(consulta, json.dumps(contexto, ensure_ascii=False))
            resumen, interpretacion = texto.resumen.strip(), texto.interpretacion.strip()
        except Exception:
            return respaldo
        if not resumen or not _cifras_validas(resumen + " " + interpretacion, _numeros_de(contexto)):
            return respaldo
        return resumen, interpretacion

    def _respuesta(self, consulta: str, datos: Dict, res: ResultadosCalculados,
                   notas: List[str]) -> RespuestaAsistente:
        resumen, interpretacion = self._texto(consulta, datos, res)
        limitaciones: List[str] = []
        advertencias: List[str] = list(notas)
        revision = False
        if res.merma:
            limitaciones.append(LIMITACION_SINTETICOS)
            cobertura = _nota_cobertura()
            if cobertura:
                limitaciones.append(cobertura)
            advertencias += res.merma.advertencias
            revision = revision or bool(res.merma.advertencias)
        if res.vision:
            limitaciones.append(LIMITACION_VISION)
            advertencias += res.vision.advertencias
            revision = revision or res.vision.estado != "evaluable"
        revision = revision or bool(notas)
        advertencias = list(dict.fromkeys(advertencias))
        return RespuestaAsistente(
            tipo="respuesta", resumen=resumen, interpretacion=interpretacion,
            resultados_calculados=res, limitaciones=limitaciones,
            advertencias=advertencias, requiere_revision_humana=revision,
        )


_ASISTENTE: Optional[Asistente] = None


def responder(consulta: str = "", ruta_imagen: Optional[str] = None,
              lote: Optional[dict] = None) -> RespuestaAsistente:
    """Funcion de conveniencia: crea el asistente una sola vez y responde."""
    global _ASISTENTE
    if _ASISTENTE is None:
        _ASISTENTE = Asistente()
    return _ASISTENTE.responder(consulta, ruta_imagen, lote)
