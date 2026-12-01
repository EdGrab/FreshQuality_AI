from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class RespuestaLLM(BaseModel):
    """Salida estructurada que se pide al LLM."""
    respuesta: str = Field(description="Respuesta en máximo 5 oraciones, con citas [n]")
    citas: List[int] = Field(default_factory=list, description="Números de fragmento citados")
    suficiente: bool = Field(default=True, description="false si los fragmentos no responden la consulta")


class Cita(BaseModel):
    n: int
    fragmento_id: str
    doc_id: str
    titulo: str
    pagina: int
    tipo: str
    url: str = ""
    extracto: str


class Fragmento(BaseModel):
    n: int
    fragmento_id: str
    doc_id: str
    titulo: str
    pagina: int
    tipo: str
    similitud: float
    url: str = ""
    sospechoso: bool = False
    texto: str


class ResultadoRAG(BaseModel):
    consulta: str
    estado: Literal["respondido", "sin_evidencia", "solo_recuperacion", "consulta_invalida"]
    respuesta: str
    citas: List[Cita] = Field(default_factory=list)
    fragmentos: List[Fragmento] = Field(default_factory=list)
    advertencias: List[str] = Field(default_factory=list)
    requiere_revision_humana: bool = False
    modo: Literal["rag", "sin_rag"] = "rag"
    contiene_documentos_ficticios: bool = False
    tiempo_s: Optional[float] = None
