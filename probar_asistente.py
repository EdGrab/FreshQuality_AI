
from src.llm.asistente import Asistente

asistente = Asistente()

consultas = [
    "¿Qué criterios de calidad debe cumplir el mango?",
    "¿Qué condiciones se recomiendan para almacenar mango?",
    "¿Cómo se debe realizar la clasificación de los mangos?",
    "¿Cuál es la capital de Francia?"
]

for consulta in consultas:
    print("\n" + "=" * 70)
    print("CONSULTA:", consulta)

    resultado = asistente.responder(consulta)

    print("\nTIPO:", resultado.tipo)
    print("\nRESPUESTA:", resultado.resumen)
    print("\nEVIDENCIA:", resultado.evidencia_documental)
    print("\nADVERTENCIAS:", resultado.advertencias)
    print("\nREVISION HUMANA:", resultado.requiere_revision_humana)
