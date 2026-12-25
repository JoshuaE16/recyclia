# Recyclia

Sube una foto de un residuo y te dice en qué contenedor va, según los colores que se usan en Cataluña.

> **In English:** upload a photo of a piece of waste and Recyclia tells you which recycling bin it goes in, using Catalonia's colour system. It combines a pretrained EfficientNet-B0 model, which I did not train, with my own mapping from detected objects to bins and a Gradio interface. On 2,527 TrashNet photos it answers 33% of the time and is right in 78% of those answers; otherwise it says it is not sure. The interface is in Catalan.

![Ilustración de Recyclia: cinco contenedores de colores con un residuo sobre cada uno](docs/portada.png)

![Recyclia clasifica una botella de plástico en el contenedor amarillo](docs/captura-groc.png)

| Vidrio | Papel | No lo sabe |
| --- | --- | --- |
| ![Botella de vino en el contenedor verde](docs/captura-verd.png) | ![Sobre en el contenedor azul](docs/captura-blau.png) | ![Lata que la app no reconoce](docs/captura-desconegut.png) |

## Cómo funciona

1. La imagen pasa por [EfficientNet-B0](https://huggingface.co/google/efficientnet-b0), un modelo de Google ya entrenado con las 1.000 clases de ImageNet.
2. `softmax` convierte la salida del modelo en probabilidades y se toman las tres más altas.
3. `residus.py` traduce el objeto detectado a su contenedor: amarillo, azul, verde, marrón o gris.
4. La interfaz, hecha con Gradio, muestra el contenedor y la confianza sumada de cada uno.

Mi trabajo está en los pasos 2 a 4. El modelo no lo he entrenado yo.

## Ejecutarla

```bash
python -m venv .venv
source .venv/bin/activate   # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Abre <http://localhost:7860>. La primera vez descarga el modelo.

Tests:

```bash
python -m unittest tests.test_residus
```

## Resultados

Medido con las 2.527 fotos de [TrashNet](https://github.com/garythung/trashnet):

| | Fotos |
| --- | --- |
| Contenedor correcto | 661 (26 %) |
| "No ho tinc clar" | 1.684 (67 %) |
| Contenedor equivocado | 182 (7 %) |

Cuando da una respuesta, acierta el 78 % de las veces. Pero responde pocas veces: ImageNet no está pensado para residuos y no conoce, por ejemplo, las latas. Por eso la app prefiere decir que no lo sabe a inventarse un contenedor.

El siguiente paso sería ajustar el modelo con fotos de residuos. La asignación es orientativa: ante la duda, manda la normativa de tu municipio.

La medición y las capturas usan los pesos de EfficientNet-B0 publicados en [timm](https://github.com/huggingface/pytorch-image-models), así que los porcentajes pueden variar un poco respecto a la versión de Hugging Face que descarga la app. Las fotos de las capturas son de TrashNet (Gary Thung y Mindy Yang, licencia MIT).

## Origen

Nació como práctica de clase en DAW, en un cuaderno de Colab. Después la pasé a una aplicación con tests y corregí la asignación de contenedores: la primera versión buscaba trozos de texto y enviaba un pelícano al contenedor amarillo, porque *pelican* contiene *can* (lata).

La interfaz está en catalán, como el proyecto original.
