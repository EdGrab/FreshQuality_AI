"""Configuracion y construccion del LLM. Para cambiar de proveedor, editar solo este archivo."""

import os
from dataclasses import dataclass

from .prompts import PROMPT_EXTRACCION, PROMPT_REDACCION
from .schemas import ConsultaExtraida, TextoRespuesta


@dataclass(frozen=True)
class ConfigLLM:
    modelo: str
    url: str
    temperatura: float
    timeout: float
    keep_alive: str


def cargar_config() -> ConfigLLM:
    """Lee la configuracion desde variables de entorno, con valores por defecto."""
    return ConfigLLM(
        modelo=os.getenv("LLM_MODELO", "qwen2.5:3b"),
        url=os.getenv("LLM_URL", "http://localhost:11434"),
        temperatura=float(os.getenv("LLM_TEMPERATURA", "0")),
        timeout=float(os.getenv("LLM_TIMEOUT", "180")),
        keep_alive=os.getenv("LLM_KEEP_ALIVE", "10m"),
    )


def _crear_llm(cfg: ConfigLLM, num_predict: int, num_ctx: int = 2048):
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=cfg.modelo,
        base_url=cfg.url,
        temperature=cfg.temperatura,
        num_ctx=num_ctx,
        num_predict=num_predict,
        keep_alive=cfg.keep_alive,
        client_kwargs={"timeout": cfg.timeout},
    )


def construir_extractor(cfg: ConfigLLM):
    """Devuelve una funcion consulta -> ConsultaExtraida."""
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages(
        [("system", PROMPT_EXTRACCION), ("human", "{consulta}")]
    )
    cadena = prompt | _crear_llm(cfg, 256).with_structured_output(ConsultaExtraida)
    return lambda consulta: cadena.invoke({"consulta": consulta})


def construir_redactor(cfg: ConfigLLM):
    """Devuelve una funcion (consulta, resultados_json) -> TextoRespuesta."""
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages(
        [("system", PROMPT_REDACCION),
         ("human", "Consulta del usuario: {consulta}\n\nRESULTADOS:\n{resultados}")]
    )
    cadena = prompt | _crear_llm(cfg, 512).with_structured_output(TextoRespuesta)
    return lambda consulta, resultados: cadena.invoke(
        {"consulta": consulta or "(sin texto)", "resultados": resultados}
    )

# ---------------------------------------------------------------- RAG

def construir_respondedor_rag(cfg: ConfigLLM, num_ctx: int = 4096, num_predict: int = 400):
    """Devuelve una funcion (consulta, fragmentos_formateados) -> RespuestaLLM."""
    from langchain_core.prompts import ChatPromptTemplate

    from ..rag.prompts import PLANTILLA_RAG, PROMPT_RAG
    from ..rag.schemas import RespuestaLLM

    prompt = ChatPromptTemplate.from_messages([("system", PROMPT_RAG), ("human", PLANTILLA_RAG)])
    cadena = prompt | _crear_llm(cfg, num_predict, num_ctx).with_structured_output(RespuestaLLM)
    return lambda consulta, fragmentos: cadena.invoke({"consulta": consulta, "fragmentos": fragmentos})


def construir_respondedor_sin_rag(cfg: ConfigLLM, num_predict: int = 400):
    """Devuelve una funcion consulta -> str (linea base sin documentos, para la evaluacion)."""
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    from ..rag.prompts import PROMPT_SIN_RAG

    prompt = ChatPromptTemplate.from_messages([("system", PROMPT_SIN_RAG), ("human", "{consulta}")])
    cadena = prompt | _crear_llm(cfg, num_predict) | StrOutputParser()
    return lambda consulta: cadena.invoke({"consulta": consulta})