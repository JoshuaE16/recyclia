"""Recyclia: puja una foto d'un residu i et diu a quin contenidor va."""

from html import escape

import gradio as gr
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

from residus import CATEGORIES, classificar_etiqueta, confianca_per_contenidor

MODEL_ID = "google/efficientnet-b0"
NUM_PREDICCIONS = 3

# Gradio imposa el seu color de text dins de gr.HTML; sense !important no es llegiria sobre blau o verd.
CSS = """
.targeta { padding: 20px; border-radius: 10px; background: var(--fons); }
.targeta, .targeta * { color: var(--text) !important; }
.targeta h2 { margin: 0 0 8px; }
.targeta hr { margin: 14px 0; border-color: currentColor; opacity: .4; }
"""

processador = AutoImageProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageClassification.from_pretrained(MODEL_ID).eval()


def predir(imatge: Image.Image) -> list[tuple[str, float]]:
    """Retorna les classes més probables amb la seva probabilitat."""
    entrades = processador(images=imatge.convert("RGB"), return_tensors="pt")
    with torch.no_grad():
        logits = model(**entrades).logits
    # softmax converteix les puntuacions del model en probabilitats que sumen 1
    probabilitats, indexs = logits.softmax(dim=-1)[0].topk(NUM_PREDICCIONS)
    return [
        (model.config.id2label[index], probabilitat)
        for index, probabilitat in zip(indexs.tolist(), probabilitats.tolist())
    ]


def crear_targeta(prediccions: list[tuple[str, float]]) -> str:
    objecte, confianca = prediccions[0]
    categoria = CATEGORIES[classificar_etiqueta(objecte)]
    llista = "".join(
        f"<li><b>{escape(etiqueta)}</b>: {puntuacio:.1%}</li>"
        for etiqueta, puntuacio in prediccions
    )
    return f"""
    <div class="targeta" style="--fons:{categoria.color_fons}; --text:{categoria.color_text}">
        <h2>{categoria.titol}</h2>
        <p><b>{categoria.contenidor}</b></p>
        <p>{categoria.exemples}</p>
        <hr>
        <p>Objecte detectat: <b>{escape(objecte)}</b> ({confianca:.1%})</p>
        <ul>{llista}</ul>
    </div>
    """


def classificar(imatge: Image.Image | None) -> tuple[str, dict[str, float]]:
    if imatge is None:
        raise gr.Error("Primer has de pujar una imatge.", print_exception=False)
    prediccions = predir(imatge)
    return crear_targeta(prediccions), confianca_per_contenidor(prediccions)


with gr.Blocks(title="Recyclia", css=CSS) as demo:
    gr.Markdown("# 🗑️ Recyclia\nPuja una imatge per saber en quin contenidor va.")
    with gr.Row():
        with gr.Column():
            entrada = gr.Image(type="pil", label="Imatge")
            boto = gr.Button("Classificar", variant="primary")
        with gr.Column():
            targeta = gr.HTML()
            distribucio = gr.Label(label="Confiança per contenidor")
    boto.click(fn=classificar, inputs=entrada, outputs=[targeta, distribucio])

if __name__ == "__main__":
    demo.launch()
