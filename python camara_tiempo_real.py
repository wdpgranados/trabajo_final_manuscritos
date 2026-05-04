"""
=============================================================
  TecnoForms - Clasificación de Dígitos Manuscritos
  Integrantes:
  FARFAN PENAGOS, CYNTHIA
  GRANADOS CULLI, WILLIAM
=============================================================
  Teclas:
    Q         -> Salir
    G         -> Guardar captura
    ESPACIO   -> Pausar / Reanudar
=============================================================
"""

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import time
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ── 1. CARGAR MODELO ─────────────────────────────────────────
print("=" * 55)
print("  TecnoForms - Camara en Tiempo Real")
print("=" * 55)
print("  Cargando modelo entrenado...")

if not os.path.exists('modelo_tecnoforms_cnn.h5'):
    print("  ERROR: No se encontro modelo_tecnoforms_cnn.h5")
    print("  Ejecuta primero mnist_solution.py para entrenar")
    exit()

modelo = keras.models.load_model('modelo_tecnoforms_cnn.h5')
print("  Modelo cargado OK")
print("  Q=Salir | G=Guardar | ESPACIO=Pausar")
print("=" * 55)

# ── 2. COLORES ────────────────────────────────────────────────
COLOR_AZUL   = (219, 99,  37)
COLOR_VERDE  = (100, 200, 100)
COLOR_ROJO   = (60,  60,  220)
COLOR_BLANCO = (255, 255, 255)
COLOR_GRIS   = (50,  50,  50)
FUENTE       = cv2.FONT_HERSHEY_SIMPLEX
CAPTURA_DIR  = 'capturas'
os.makedirs(CAPTURA_DIR, exist_ok=True)


# ── 3. PREPROCESAR FRAME ──────────────────────────────────────
def preprocesar_frame(frame, x, y, w, h):
    """
    Extrae el ROI y lo prepara para la CNN.
    - Corrige efecto espejo de camara frontal
    - Umbral estricto para evitar confusion con el 8
    - Filtro morfologico para eliminar ruido de fondo
    """
    roi  = frame[y:y+h, x:x+w]

    # Corregir efecto espejo de camara frontal
    roi  = cv2.flip(roi, 1)

    # Escala de grises
    gris = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Aumentar contraste con CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gris  = clahe.apply(gris)

    # Suavizado para reducir ruido
    suavizado = cv2.GaussianBlur(gris, (5, 5), 0)

    # Umbral fijo mas estricto — evita confundir ruido con digitos
    _, binaria = cv2.threshold(
        suavizado, 80, 255,
        cv2.THRESH_BINARY_INV
    )

    # Filtro morfologico — elimina puntos pequenos de ruido
    kernel  = np.ones((3, 3), np.uint8)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN,  kernel)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel)

    # Encontrar contorno principal del digito
    contornos, _ = cv2.findContours(
        binaria, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if contornos:
        c    = max(contornos, key=cv2.contourArea)
        area = cv2.contourArea(c)
        cx, cy, cw, ch = cv2.boundingRect(c)

        # Area minima para ignorar ruido de fondo
        if cw > 30 and ch > 30 and area > 800:
            recortado = binaria[cy:cy+ch, cx:cx+cw]

            # Hacer cuadrado
            lado     = max(cw, ch)
            cuadrado = np.zeros((lado, lado), dtype=np.uint8)
            ox = (lado - cw) // 2
            oy = (lado - ch) // 2
            cuadrado[oy:oy+ch, ox:ox+cw] = recortado

            # Agregar margen 20%
            margen     = int(lado * 0.2)
            con_margen = np.zeros(
                (lado + margen*2, lado + margen*2), dtype=np.uint8
            )
            con_margen[margen:margen+lado,
                       margen:margen+lado] = cuadrado
            redim = cv2.resize(
                con_margen, (28, 28), interpolation=cv2.INTER_AREA
            )
        else:
            # No hay digito valido — devolver imagen vacia
            redim = np.zeros((28, 28), dtype=np.uint8)
    else:
        redim = np.zeros((28, 28), dtype=np.uint8)

    normalizada = redim.astype('float32') / 255.0
    lista       = normalizada.reshape(1, 28, 28, 1)
    return lista, redim


# ── 4. DIBUJAR BARRAS DE PROBABILIDAD ────────────────────────
def dibujar_barras(frame, probabilidades, x_inicio, y_inicio):
    ancho_max  = 150
    alto_barra = 16
    separacion = 20

    for i, prob in enumerate(probabilidades):
        y_pos       = y_inicio + i * separacion
        ancho       = int(prob * ancho_max)
        color_barra = COLOR_AZUL if i == np.argmax(probabilidades) \
                      else (120, 120, 120)

        cv2.rectangle(frame,
                      (x_inicio, y_pos),
                      (x_inicio + ancho_max, y_pos + alto_barra - 4),
                      (70, 70, 70), -1)
        if ancho > 0:
            cv2.rectangle(frame,
                          (x_inicio, y_pos),
                          (x_inicio + ancho, y_pos + alto_barra - 4),
                          color_barra, -1)

        cv2.putText(frame, str(i),
                    (x_inicio - 18, y_pos + 12),
                    FUENTE, 0.45, COLOR_BLANCO, 1)
        cv2.putText(frame, f'{prob*100:.1f}%',
                    (x_inicio + ancho_max + 4, y_pos + 12),
                    FUENTE, 0.38, COLOR_BLANCO, 1)


# ── 5. DIBUJAR PANEL LATERAL ──────────────────────────────────
def dibujar_panel(frame, digito, confianza, probabilidades,
                  fps, pausado, img_28x28, hay_digito):
    h, w    = frame.shape[:2]
    panel_x = w - 260

    # Fondo panel
    cv2.rectangle(frame, (panel_x, 0), (w, h), COLOR_GRIS, -1)
    cv2.line(frame, (panel_x, 0), (panel_x, h), COLOR_AZUL, 2)

    # Titulo
    cv2.putText(frame, 'TecnoForms',
                (panel_x + 12, 32), FUENTE, 0.65, COLOR_AZUL, 2)
    cv2.putText(frame, 'Clasificador CNN',
                (panel_x + 10, 52), FUENTE, 0.45, (180, 180, 180), 1)
    cv2.line(frame, (panel_x+8, 62), (w-8, 62), (100, 100, 100), 1)

    # Digito predicho o mensaje de espera
    if hay_digito:
        color_pred = COLOR_VERDE if confianza >= 90 else COLOR_ROJO
        cv2.putText(frame, str(digito),
                    (panel_x + 85, 135), FUENTE, 3.5, color_pred, 7)
        cv2.putText(frame, 'PREDICCION',
                    (panel_x + 55, 158), FUENTE, 0.42, (180, 180, 180), 1)
    else:
        cv2.putText(frame, '?',
                    (panel_x + 95, 135), FUENTE, 3.5, (120, 120, 120), 7)
        cv2.putText(frame, 'ESPERANDO...',
                    (panel_x + 40, 158), FUENTE, 0.42, (120, 120, 120), 1)
        color_pred = (120, 120, 120)

    # Barra de confianza
    texto_conf = f'Confianza: {confianza:.1f}%' if hay_digito \
                 else 'Confianza: --'
    cv2.putText(frame, texto_conf,
                (panel_x + 12, 185), FUENTE, 0.5, color_pred, 1)
    if hay_digito:
        barra_conf = int((confianza / 100) * 220)
        cv2.rectangle(frame, (panel_x+12, 192),
                      (panel_x+232, 204), (70, 70, 70), -1)
        cv2.rectangle(frame, (panel_x+12, 192),
                      (panel_x+12+barra_conf, 204), color_pred, -1)

    cv2.line(frame, (panel_x+8, 214), (w-8, 214), (100, 100, 100), 1)

    # Probabilidades
    cv2.putText(frame, 'Probabilidades:',
                (panel_x+12, 232), FUENTE, 0.46, COLOR_BLANCO, 1)
    dibujar_barras(frame, probabilidades, panel_x+28, 240)

    cv2.line(frame, (panel_x+8, 446), (w-8, 446), (100, 100, 100), 1)

    # Vista previa 28x28
    cv2.putText(frame, 'Vista 28x28:',
                (panel_x+10, 464), FUENTE, 0.38, (180, 180, 180), 1)

    preview     = cv2.resize(img_28x28, (50, 50),
                             interpolation=cv2.INTER_NEAREST)
    preview_bgr = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)

    y1 = min(472, h - 52)
    y2 = min(y1 + 50, h)
    x1 = panel_x + 10
    x2 = min(x1 + 50, w)

    if y2 > y1 and x2 > x1:
        frame[y1:y2, x1:x2] = preview_bgr[:y2-y1, :x2-x1]

    # Estado y FPS
    estado       = 'PAUSADO' if pausado else f'FPS: {fps:.0f}'
    color_estado = COLOR_ROJO if pausado else COLOR_VERDE
    cv2.putText(frame, estado,
                (panel_x+12, h-12), FUENTE, 0.48, color_estado, 1)

    return frame


# ── 6. BUCLE PRINCIPAL ────────────────────────────────────────
def main():
    print("  Abriendo camara...")

    # CAP_DSHOW obligatorio para Windows
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("  Camara 0 no disponible, intentando camara 1...")
        cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("  ERROR: No se pudo abrir ninguna camara")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  800)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    ret, _ = cap.read()
    if not ret:
        print("  ERROR: Camara abierta pero no lee frames")
        cap.release()
        return

    print("  Camara abierta OK")
    print("  Consejo: marcador NEGRO GRUESO sobre papel BLANCO")
    print("  El digito debe ocupar el 60% del recuadro verde")

    # Estado inicial
    pausado        = False
    digito_actual  = 0
    confianza_act  = 0.0
    probs_actuales = np.zeros(10)
    contador_guard = 0
    t_anterior     = time.time()
    fps            = 0
    img_preview    = np.zeros((28, 28), dtype=np.uint8)
    hay_digito     = False
    roi_size       = 240

    while True:
        ret, frame = cap.read()
        if not ret:
            print("  ERROR: Se perdio la conexion con la camara")
            break

        # Voltear frame completo
        frame   = cv2.flip(frame, 1)
        h, w    = frame.shape[:2]
        panel_x = w - 260

        # ROI centrado
        area_util = panel_x
        x_roi     = (area_util - roi_size) // 2
        y_roi     = (h - roi_size) // 2

        # FPS
        t_actual   = time.time()
        fps        = 1.0 / max(t_actual - t_anterior, 0.001)
        t_anterior = t_actual

        if not pausado:
            img_prep, img_28 = preprocesar_frame(
                frame, x_roi, y_roi, roi_size, roi_size
            )
            img_preview = img_28

            # Solo predecir si hay pixeles activos (digito detectado)
            hay_digito = img_28.sum() > 1000

            if hay_digito:
                probabilidades = modelo.predict(img_prep, verbose=0)[0]
                digito_actual  = int(np.argmax(probabilidades))
                confianza_act  = float(probabilidades[digito_actual]) * 100
                probs_actuales = probabilidades
            else:
                probs_actuales = np.zeros(10)
                confianza_act  = 0.0

        # Dibujar ROI
        color_roi = COLOR_VERDE if confianza_act >= 90 else COLOR_ROJO
        cv2.rectangle(frame,
                      (x_roi, y_roi),
                      (x_roi + roi_size, y_roi + roi_size),
                      color_roi, 3)

        # Esquinas decorativas
        largo  = 20
        grosor = 4
        for px, py in [(x_roi,           y_roi),
                       (x_roi + roi_size, y_roi),
                       (x_roi,           y_roi + roi_size),
                       (x_roi + roi_size, y_roi + roi_size)]:
            dx = largo  if px == x_roi else -largo
            dy = largo  if py == y_roi else -largo
            cv2.line(frame, (px, py), (px+dx, py), COLOR_AZUL, grosor)
            cv2.line(frame, (px, py), (px, py+dy), COLOR_AZUL, grosor)

        # Instruccion sobre el ROI
        cv2.putText(frame, 'Pon el digito aqui',
                    (x_roi+35, y_roi-10),
                    FUENTE, 0.6, COLOR_BLANCO, 1)

        # Prediccion debajo del ROI
        if hay_digito:
            color_texto = COLOR_VERDE if confianza_act >= 90 else COLOR_ROJO
            cv2.putText(frame,
                        f'Digito: {digito_actual}  ({confianza_act:.1f}%)',
                        (x_roi+10, y_roi+roi_size+30),
                        FUENTE, 0.85, color_texto, 2)
        else:
            cv2.putText(frame, 'Muestra un digito...',
                        (x_roi+20, y_roi+roi_size+30),
                        FUENTE, 0.75, (150, 150, 150), 2)

        # Panel lateral
        frame = dibujar_panel(
            frame, digito_actual, confianza_act,
            probs_actuales, fps, pausado, img_preview, hay_digito
        )

        # Instrucciones esquina inferior
        for idx, txt in enumerate(['Q: Salir',
                                    'G: Guardar',
                                    'ESPACIO: Pausar']):
            cv2.putText(frame, txt,
                        (10, h-55+idx*18),
                        FUENTE, 0.4, (150, 150, 150), 1)

        cv2.imshow('TecnoForms - Clasificador en Tiempo Real', frame)

        tecla = cv2.waitKey(1) & 0xFF

        if tecla == ord('q') or tecla == ord('Q'):
            print("  Cerrando camara...")
            break
        elif tecla == 32:
            pausado = not pausado
            print('  PAUSADO' if pausado else '  REANUDADO')
        elif tecla == ord('g') or tecla == ord('G'):
            contador_guard += 1
            nombre = (f'{CAPTURA_DIR}/captura_{contador_guard:03d}'
                      f'_digito{digito_actual}.png')
            cv2.imwrite(nombre, frame)
            print(f"  Guardado: {nombre}")

    cap.release()
    cv2.destroyAllWindows()
    print("  Camara cerrada.")


# ── 7. EJECUTAR ───────────────────────────────────────────────
if __name__ == '__main__':
    main()