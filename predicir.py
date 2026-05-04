"""
=============================================================
TecnoForms - Clasificación de Dígitos Manuscritos
Integrantes:
FARFAN PENAGOS, CYNTHIA
GRANADOS CULLI, WILLIAM
=============================================================
TecnoForms - Predictor de dígitos manuscritos
Usa el modelo ya entrenado para predecir nuevas imágenes
=============================================================
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from PIL import Image
import sys
import os

# ── 1. CARGAR MODELO ENTRENADO ────────────────────────────────
print("Cargando modelo entrenado...")
modelo = keras.models.load_model('modelo_tecnoforms_cnn.h5')
print("Modelo cargado OK")

# ── 2. FUNCIÓN PARA PREPROCESAR IMAGEN NUEVA ─────────────────
def preprocesar_imagen(ruta_imagen):
    """
    Prepara cualquier imagen externa para el modelo.
    Acepta: JPG, PNG, BMP
    """
    # Abrir imagen y convertir a escala de grises
    img = Image.open(ruta_imagen).convert('L')

    # Redimensionar a 28x28 (tamaño que espera el modelo)
    img = img.resize((28, 28))

    # Convertir a array numpy
    img_array = np.array(img).astype('float32')

    # Invertir colores si el fondo es blanco
    # MNIST tiene fondo negro y dígito blanco
    if img_array.mean() > 127:
        img_array = 255 - img_array

    # Normalizar [0,255] → [0.0, 1.0]
    img_array = img_array / 255.0

    # Reshape para CNN: (1, 28, 28, 1)
    img_array = img_array.reshape(1, 28, 28, 1)

    return img_array

# ── 3. FUNCIÓN PARA PREDECIR ──────────────────────────────────
def predecir_digito(ruta_imagen):
    """
    Recibe la ruta de una imagen y devuelve el dígito predicho
    """
    # Verificar que el archivo existe
    if not os.path.exists(ruta_imagen):
        print(f"ERROR: No se encontró el archivo: {ruta_imagen}")
        return

    # Preprocesar
    img_preparada = preprocesar_imagen(ruta_imagen)

    # Predecir
    probabilidades = modelo.predict(img_preparada, verbose=0)
    digito_predicho = np.argmax(probabilidades)
    confianza = probabilidades[0][digito_predicho] * 100

    # ── Mostrar resultado visual ──────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle('TecnoForms — Resultado de Clasificación',
                 fontsize=13, fontweight='bold')

    # Imagen original
    img_original = Image.open(ruta_imagen).convert('L')
    axes[0].imshow(img_original, cmap='gray')
    axes[0].set_title('Imagen ingresada', fontsize=11)
    axes[0].axis('off')

    # Gráfica de probabilidades Softmax
    digitos = list(range(10))
    probs   = probabilidades[0] * 100
    colores = ['#2563EB' if i == digito_predicho else '#CBD5E1' for i in digitos]

    axes[1].bar(digitos, probs, color=colores, width=0.7)
    axes[1].set_xticks(digitos)
    axes[1].set_xlabel('Dígito')
    axes[1].set_ylabel('Probabilidad (%)')
    axes[1].set_title(
        f'Predicción: {digito_predicho}  |  Confianza: {confianza:.2f}%',
        fontsize=11, fontweight='bold', color='#1A3A6B'
    )
    axes[1].set_ylim([0, 110])

    # Etiqueta encima de la barra ganadora
    axes[1].text(
        digito_predicho, probs[digito_predicho] + 2,
        f'{confianza:.1f}%',
        ha='center', fontweight='bold', color='#2563EB'
    )

    plt.tight_layout()
    plt.savefig('resultado_prediccion.png', dpi=150, bbox_inches='tight')
    plt.show()

    # ── Imprimir resultado en consola ─────────────────────────
    print("\n" + "="*45)
    print(f"  Imagen:    {ruta_imagen}")
    print(f"  Dígito:    {digito_predicho}")
    print(f"  Confianza: {confianza:.2f}%")
    print("="*45)

    # Alerta si la confianza es baja
    if confianza < 90:
        print("Confianza baja — revisar imagen manualmente")
    else:
        print("Clasificación automática aprobada")
    print("="*45)

    return digito_predicho, confianza


# ── 4. EJECUTAR ───────────────────────────────────────────────
if __name__ == '__main__':
 
    #ruta = 'mi_digito.png','mi_digito1.png','mi_digito2.png'

    #predecir_digito(ruta)
    
    imagenes = ['mi_digito.png','mi_digito1.png','mi_digito2.png']

for img in imagenes:
    predecir_digito(img)