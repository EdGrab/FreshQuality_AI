"""FreshQuality AI - interfaz principal (Streamlit)."""
import streamlit as st

from ui.vista_asistente import pantalla_asistente
from ui.vista_inspeccion import pantalla_inspeccion
from ui.vista_agente import pantalla_agente
from ui.vista_reportes import mostrar_reportes

st.session_state.setdefault("vista", "inicio")

st.set_page_config(
    page_title="FreshQuality AI",
    layout="wide",
    # En el inicio no hay barra lateral; en las pantallas secundarias el menu
    # se muestra desplegado en ella.
    initial_sidebar_state="collapsed" if st.session_state["vista"] == "inicio" else "expanded",
)

# ---------------------------------------------------------------- estilos
# Paleta (por prioridad): #0a0b0a  #d0ff00  #fefffe  #d6d6d1
ESTILOS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;500;700&display=swap');

:root {
    --fq-negro: #0a0b0a;
    --fq-lima: #fb6c3a;
    --fq-blanco: #fefffe;
    --fq-gris: #d6d6d1;
    --fq-linea: rgba(214, 214, 209, 0.16);
    --fq-superficie: rgba(214, 214, 209, 0.04);
}

/* ---------- Base ---------- */
.stApp { background-color: var(--fq-negro); color: var(--fq-blanco); }
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea,
.stApp button, .stApp summary,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"],
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
    font-family: 'Roboto', sans-serif !important;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"], [data-testid="stAppDeployButton"] { display: none; }
[data-testid="stMainBlockContainer"], .block-container {
    animation: fq-aparecer 0.45s ease-out;
}
@keyframes fq-aparecer {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: none; }
}

/* ---------- Titulos y subtitulos: MAYUSCULAS, negrita, Roboto ---------- */
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--fq-blanco);
}
[data-testid="stHeaderActionElements"] { display: none !important; }

/* Texto secundario */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {
    color: var(--fq-gris) !important; opacity: 1 !important;
}

.stApp hr { border: none; border-top: 1px solid var(--fq-linea); }

/* ---------- Cabecera ---------- */
.st-key-cabecera { padding-top: 0.5rem; }
.st-key-cabecera h1 {
    text-align: center; letter-spacing: 0.22em; padding-left: 0.22em;
    font-size: 2.4rem;
}
.st-key-cabecera [data-testid="stCaptionContainer"] { text-align: center; }
.st-key-cabecera [data-testid="stCaptionContainer"] * {
    color: var(--fq-lima) !important; letter-spacing: 0.04em;
}
.st-key-cabecera::after {
    content: ""; display: block; width: 56px; height: 3px;
    margin: 0.3rem auto 0; border-radius: 2px; background: var(--fq-lima);
}

/* ---------- Botones ---------- */
[data-testid^="stBaseButton"], .stApp button[kind="primary"], .stApp button[kind="secondary"] {
    border-radius: 8px !important;
    transition: background 0.2s ease, border-color 0.2s ease, color 0.2s ease;
}
[data-testid^="stBaseButton"] p, .stApp button[kind] p {
    text-transform: uppercase; letter-spacing: 0.08em;
    font-weight: 500; font-size: 0.82rem;
}
[data-testid="stBaseButton-primary"], .stApp button[kind="primary"] {
    background: var(--fq-lima) !important;
    border: 1px solid var(--fq-lima) !important;
    color: var(--fq-negro) !important;
}
[data-testid="stBaseButton-primary"] *, .stApp button[kind="primary"] * {
    color: var(--fq-negro) !important;
}
[data-testid="stBaseButton-primary"]:hover, .stApp button[kind="primary"]:hover {
    background: var(--fq-blanco) !important; border-color: var(--fq-blanco) !important;
}
[data-testid="stBaseButton-secondary"], .stApp button[kind="secondary"] {
    background: transparent !important;
    border: 1px solid rgba(214, 214, 209, 0.35) !important;
    color: var(--fq-blanco) !important;
}
[data-testid="stBaseButton-secondary"]:hover, .stApp button[kind="secondary"]:hover {
    border-color: var(--fq-lima) !important; color: var(--fq-lima) !important;
}
[data-testid="stBaseButton-secondary"]:hover *, .stApp button[kind="secondary"]:hover * {
    color: var(--fq-lima) !important;
}

/* ---------- Menu principal (tarjetas) ---------- */
[class*="st-key-fila_"] {
    border: 1px solid var(--fq-linea); border-radius: 14px;
    padding: 1.1rem 1.25rem; background: var(--fq-superficie);
    transition: border-color 0.2s ease, transform 0.2s ease, background 0.2s ease;
}
[class*="st-key-fila_"]:hover {
    border-color: var(--fq-lima); transform: translateY(-2px);
    background: rgba(208, 255, 0, 0.03);
}
[class*="st-key-fila2_"] {
    border-top: 1px solid var(--fq-linea); padding: 1.1rem 1.25rem 0 1.25rem;
}
[class*="st-key-fila"] h3, [class*="st-key-fila"] h4 {
    font-size: 1.05rem; letter-spacing: 0.1em; margin: 0; padding: 0 0 0.2rem 0;
}
[class*="st-key-fila"] [data-testid="stColumn"]:first-child [data-testid="stCaptionContainer"] *,
[class*="st-key-fila"] [data-testid="column"]:first-child [data-testid="stCaptionContainer"] * {
    color: var(--fq-lima) !important; font-size: 1.75rem; font-weight: 700; line-height: 1;
}
[class*="st-key-fila2_"] [data-testid="stColumn"]:first-child [data-testid="stCaptionContainer"] *,
[class*="st-key-fila2_"] [data-testid="column"]:first-child [data-testid="stCaptionContainer"] * {
    color: var(--fq-gris) !important;
}

/* ---------- Barra lateral (menu desplazado) ---------- */
[data-testid="stSidebar"] {
    background-color: var(--fq-negro);
    background-image: linear-gradient(var(--fq-superficie), var(--fq-superficie));
    border-right: 1px solid var(--fq-linea);
    animation: fq-entrar 0.5s cubic-bezier(0.22, 0.9, 0.3, 1);
}
@keyframes fq-entrar {
    from { transform: translateX(-100%); opacity: 0; }
    to   { transform: none; opacity: 1; }
}
.st-key-marca_lateral h3 { font-size: 1.1rem; letter-spacing: 0.18em; margin: 0; padding: 0; }
.st-key-marca_lateral [data-testid="stCaptionContainer"] * { color: var(--fq-lima) !important; }
.st-key-menu_lateral { gap: 0.35rem; }
.st-key-menu_lateral [data-testid="stCaptionContainer"] * {
    text-transform: uppercase; letter-spacing: 0.14em; font-size: 0.72rem;
}
.st-key-menu_lateral button { justify-content: flex-start; padding: 0.65rem 0.9rem; }
.st-key-menu_lateral button > div { justify-content: flex-start; width: 100%; }
.st-key-menu_lateral button p { text-align: left; }
.st-key-menu_lateral [data-testid="stBaseButton-secondary"],
.st-key-menu_lateral button[kind="secondary"] { border-color: transparent !important; }
.st-key-menu_lateral [data-testid="stBaseButton-secondary"]:hover,
.st-key-menu_lateral button[kind="secondary"]:hover {
    background: var(--fq-superficie) !important; border-color: var(--fq-linea) !important;
}

/* ---------- Asistente: dialogos en Roboto, sin negrita, formato oracion ---------- */
[data-testid="stChatMessage"] {
    background: transparent; border: 1px solid var(--fq-linea);
    border-radius: 12px; padding: 1rem 1.1rem;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    background: var(--fq-superficie); border-left: 3px solid var(--fq-lima);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: rgba(208, 255, 0, 0.05); border-color: rgba(208, 255, 0, 0.18);
}
[data-testid="stChatMessageAvatarAssistant"] { background: var(--fq-lima) !important; color: var(--fq-negro) !important; }
[data-testid="stChatMessageAvatarUser"] { background: var(--fq-gris) !important; color: var(--fq-negro) !important; }

[data-testid="stChatMessage"] :is(p, li, strong, b, em, label, summary p,
                                  h1, h2, h3, h4, h5, h6),
[data-testid="stChatMessage"] [data-testid="stMetricValue"],
[data-testid="stChatMessage"] [data-testid="stMetricValue"] * {
    font-weight: 400 !important; text-transform: none !important; letter-spacing: normal !important;
}
[data-testid="stChatMessage"] :is(p, li, h1, h2, h3, h4, h5, h6)::first-letter {
    text-transform: uppercase;
}
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li {
    color: var(--fq-blanco); line-height: 1.65;
}
[data-testid="stChatMessage"] strong, [data-testid="stChatMessage"] b { color: var(--fq-lima); }
[data-testid="stChatMessage"] [data-testid="stCaptionContainer"] * {
    color: var(--fq-lima) !important; font-size: 0.78rem;
}

/* Metricas, desplegables y alertas */
[data-testid="stMetric"] {
    border: 1px solid var(--fq-linea); border-radius: 10px;
    padding: 0.8rem 1rem; background: var(--fq-superficie);
}
[data-testid="stMetricLabel"] * { color: var(--fq-gris) !important; }
[data-testid="stMetricValue"] { color: var(--fq-lima); font-size: 1.5rem; }
[data-testid="stExpander"] details {
    border: 1px solid var(--fq-linea) !important; border-radius: 10px;
}
[data-testid="stExpander"] summary:hover, [data-testid="stExpander"] summary:hover * {
    color: var(--fq-lima) !important;
}
[data-testid="stAlert"] { border-radius: 10px; }

/* Ejemplos de consulta */
.st-key-ejemplos {
    border: 1px dashed var(--fq-linea); border-radius: 12px; padding: 1rem 1.25rem;
}
.st-key-ejemplos [data-testid="stCaptionContainer"] * {
    color: var(--fq-lima) !important; text-transform: uppercase;
    letter-spacing: 0.14em; font-size: 0.72rem;
}
.st-key-ejemplos li { color: var(--fq-gris); }

/* Caja de escritura */
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: var(--fq-negro); }
[data-testid="stChatInput"] {
    border: 1px solid rgba(214, 214, 209, 0.25) !important; border-radius: 12px !important;
    background: var(--fq-superficie) !important;
}
[data-testid="stChatInput"]:focus-within { border-color: var(--fq-lima) !important; }
[data-testid="stChatInputSubmitButton"] { color: var(--fq-lima) !important; }
</style>
"""
st.markdown(ESTILOS, unsafe_allow_html=True)
st.markdown("""
<style>
.st-key-cabecera_inspeccion { padding-top: .4rem; }
.st-key-cabecera_inspeccion h1 { letter-spacing: .12em; }
[data-testid="stForm"] { border: 0; padding: 0; }
[data-testid="stMetric"] { background: #141514; border-left: 2px solid #fb6c3a; padding: .7rem; }
[data-testid="stFileUploader"] section { border-color: #d6d6d1; }
.st-key-cabecera_inspeccion + hr { border-color: rgba(214,214,209,.2); }
[data-testid="stStatusWidget"] { border-color: rgba(214,214,209,.25); }
</style>
""", unsafe_allow_html=True)

# Secciones: clave -> (numero, titulo, descripcion)
SECCIONES = {
    "inspeccion": ("01", "Inspección de lotes",
                   "Registra las condiciones del lote y ejecuta el análisis de merma y visión."),
    "asistente": ("02", "Asistente de IA",
                  "Consultas de manejo y conservación con citas, e inspección de lotes con aprobación de Calidad."),
    "historial_reportes": ("03", "Agente y reportes",
                       "Inspección inteligente de lotes y consulta de resultados técnicos de los modelos."),
}


def ir_a(vista):
    st.session_state["vista"] = vista


def fila_principal(clave):
    numero, titulo, descripcion = SECCIONES[clave]
    with st.container(key=f"fila_{clave}"):
        c_num, c_texto, c_boton = st.columns([1, 7, 2], vertical_alignment="center")
        c_num.caption(numero)
        c_texto.subheader(titulo)
        c_texto.caption(descripcion)
        c_boton.button("Abrir", key=f"abrir_{clave}", type="primary",
                       width="stretch", on_click=ir_a, args=(clave,))


def fila_secundaria(clave):
    numero, titulo, descripcion = SECCIONES[clave]
    with st.container(key=f"fila2_{clave}"):
        c_num, c_texto, c_boton = st.columns([1, 7, 2], vertical_alignment="center")
        c_num.caption(numero)
        c_texto.markdown(f"#### {titulo}")
        c_texto.caption(descripcion)
        c_boton.button("Abrir", key=f"abrir_{clave}", width="stretch",
                       on_click=ir_a, args=(clave,))


def menu_lateral(actual):
    """El menu principal, desplazado a la barra lateral en las pantallas secundarias."""
    with st.sidebar:
        with st.container(key="marca_lateral"):
            st.markdown("### FreshQuality AI")
            st.caption("Inspección de calidad y merma en lotes de mango")
        st.divider()
        with st.container(key="menu_lateral"):
            st.caption("Menú")
            st.button("Inicio", key="lateral_inicio", width="stretch",
                      on_click=ir_a, args=("inicio",))
            for clave, (numero, titulo, _) in SECCIONES.items():
                st.button(f"{numero}  ·  {titulo}", key=f"lateral_{clave}", width="stretch",
                          type="primary" if clave == actual else "secondary",
                          on_click=ir_a, args=(clave,))

def pantalla_historial_reportes():
    st.subheader("AGENTE Y REPORTES")
    st.caption("Selecciona el módulo que deseas consultar.")

    modulo = st.radio(
        "Módulo",
        ["Agente de inspección", "Reportes"],
        horizontal=True,
        key="modulo_calidad",
        label_visibility="collapsed",
    )

    if modulo == "Agente de inspección":
        pantalla_agente()
    else:
        if st.button("Volver al inicio", key="reportes_volver"):
            ir_a("inicio")
            st.rerun()

        mostrar_reportes()

def pantalla_inicio():
    with st.container(key="cabecera"):
        st.title("FRESHQUALITY AI")
        st.caption("Inspección de calidad y merma en lotes de mango")
    st.divider()

    fila_principal("inspeccion")
    fila_principal("asistente")
    fila_principal("historial_reportes")


def pantalla_pendiente(clave):
    st.subheader(SECCIONES[clave][1])
    st.caption("Pantalla pendiente de implementación.")
    st.button("Volver al inicio", on_click=ir_a, args=("inicio",))


vista = st.session_state["vista"]

if vista == "inicio":
    pantalla_inicio()
else:
    menu_lateral(vista)

    if vista == "inspeccion":
        pantalla_inspeccion()
    elif vista == "asistente":
        pantalla_asistente()
    elif vista == "historial_reportes":
        pantalla_historial_reportes()