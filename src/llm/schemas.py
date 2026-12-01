"""Esquemas Pydantic: extraccion, resultados y respuesta final."""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class ConsultaExtraida(BaseModel):
    """Datos que el LLM extrae del texto del usuario."""

    pide_estimacion: bool = Field(
        default=False,
        description="true si pide estimar la merma o el riesgo de un lote, o entrega datos de un lote",
    )
    temperatura_c: Optional[float] = Field(
        default=None, description="Temperatura de almacenamiento en grados Celsius; null si no se menciona")
    humedad_relativa: Optional[float] = Field(
        default=None, description="Humedad relativa en porcentaje; null si no se menciona")
    dias_almacenamiento: Optional[float] = Field(
        default=None, description="Dias de almacenamiento; null si no se menciona")
    tipo_empaque: Optional[str] = Field(
        default=None, description="Tipo de empaque tal como lo escribe el usuario; null si no se menciona")


class TextoRespuesta(BaseModel):
    """Texto que redacta el LLM. Las cifras y los resultados no los escribe el LLM."""

    resumen: str = Field(description="Maximo 2 oraciones con la conclusion principal")
    interpretacion: str = Field(description="Maximo 4 oraciones que explican el resultado")


class ResultadoMerma(BaseModel):
    merma_estimada: float
    incertidumbre: float
    intervalo: List[float]
    nivel_riesgo: str
    advertencias: List[str] = Field(default_factory=list)


class ResultadoVision(BaseModel):
    defecto: Optional[str] = None
    confianza: Optional[float] = None
    estado: str
    advertencias: List[str] = Field(default_factory=list)


class ResultadosCalculados(BaseModel):
    """Salidas de los modelos, copiadas tal cual; el LLM no las modifica."""

    merma: Optional[ResultadoMerma] = None
    vision: Optional[ResultadoVision] = None


class RespuestaAsistente(BaseModel):
    tipo: Literal["respuesta", "aclaracion", "sin_evidencia"]
    resumen: str
    interpretacion: str = ""
    preguntas_aclaracion: List[str] = Field(default_factory=list)
    resultados_calculados: ResultadosCalculados = Field(default_factory=ResultadosCalculados)
    evidencia_documental: str = "No se recuperaron citas documentales."
    limitaciones: List[str] = Field(default_factory=list)
    advertencias: List[str] = Field(default_factory=list)
    requiere_revision_humana: bool = False