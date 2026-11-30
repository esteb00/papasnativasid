import io
from html import escape

import streamlit as st
import torch
from PIL import Image

from comun import MODELO, abrir_foto, crear_red, transformar

st.set_page_config(page_title="Papas nativas del Perú", page_icon="🥔", layout="centered")
st.markdown("""
<style>
.block-container {max-width: 43rem; padding-top: 3.6rem;}
.portada {border-top: 4px solid #536944; padding: 1.8rem 0 .8rem;}
.portada h1 {font: 500 clamp(2.6rem,8vw,4rem)/1.03 Georgia,serif;
letter-spacing: -.045em; color: #354730; margin: 0; padding: 0;}
.portada p {color:#52584a; margin: .9rem 0 .4rem; max-width: 36rem;}
.ficha {background:#e9efdf;color:#263624;border-left:4px solid #546c43;
padding:1rem 1.2rem;border-radius:.4rem;}
.ficha strong {display:block;font: 500 2rem/1.3 Georgia,serif;}
@media(max-width:600px){.block-container{padding:3.1rem 1rem 2rem;}}
</style>
<header class="portada"><h1>Papas nativas<br>del Perú</h1>
<p>Fotografía una papa con la piel visible y buena luz para consultar su variedad en el catálogo.</p>
</header>
""", unsafe_allow_html=True)


@st.cache_resource
def cargar(version):
    datos = torch.load(MODELO, map_location="cpu", weights_only=True)
    red = crear_red(datos["clases"])
    red.load_state_dict(datos["estado"])
    return red.eval(), datos["clases"], datos["umbral"]


def identificar(imagen):
    red, clases, umbral = cargar(MODELO.stat().st_mtime_ns)
    with torch.inference_mode():
        entrada = transformar()(imagen).unsqueeze(0)
        valor, indice = red(entrada).softmax(1).max(1)
    return clases[indice.item()], valor.item(), umbral


modo = st.radio("Elige cómo añadir la foto", ["Subir foto", "Usar cámara"], horizontal=True)
if modo == "Subir foto":
    archivo = st.file_uploader("Selecciona una foto", type=["jpg", "jpeg", "png", "webp"])
else:
    archivo = st.camera_input("Toma una foto de la papa")
    st.caption("Si la cámara está bloqueada, puedes usar «Subir foto».")

disponible = MODELO.is_file()
if not disponible:
    st.info("Vista previa disponible. Para clasificar, coloca papas_resnet18.pt junto a app.py.")

if archivo is not None:
    try:
        imagen = abrir_foto(io.BytesIO(archivo.getvalue()))
    except (ValueError, OSError, Image.DecompressionBombError):
        st.error("Selecciona una imagen JPG, PNG o WebP legible de hasta 24 megapíxeles.")
    else:
        if modo == "Subir foto":
            vista = imagen.copy()
            vista.thumbnail((640, 320))
            st.image(vista, caption="Foto seleccionada")
        if st.button("Identificar variedad", type="primary", use_container_width=True, disabled=not disponible):
            with st.spinner("Analizando la foto…"):
                codigo, puntuacion, umbral = identificar(imagen)
            if umbral is None or puntuacion < umbral:
                st.warning("Identificación no confiable. Prueba con otra toma o solicita una revisión.")
            else:
                st.markdown(f'<div class="ficha">Variedad estimada<strong>{escape(codigo)}</strong></div>',
                            unsafe_allow_html=True)
            st.caption(f"Puntuación del modelo: {puntuacion:.1%}. Una papa ajena al catálogo también puede recibir una puntuación alta.")

with st.expander("Acerca del catálogo"):
    st.write("El modelo distingue 83 variedades identificadas por códigos. Por ejemplo, V4 es la etiqueta de una variedad en la colección.")
    st.markdown("Fotografías de entrenamiento: estudiantes de la UNSAAC (2024). [Colección en Hugging Face · CC BY-NC 4.0](https://huggingface.co/datasets/ayayon/papas-nativas-peru-83-variedades)")
