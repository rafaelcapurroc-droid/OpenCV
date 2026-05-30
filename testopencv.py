import cv2
import numpy as np
import time

# ──────────────────────────────────────────────
# CONFIGURACIÓN
# ──────────────────────────────────────────────
ID_CAMARA = 0          # Cambia si usas otra cámara
UMBRAL_NEGRO = 60      # 0–255: píxeles con valor < este umbral se consideran "negros"
AREA_MINIMA = 200      # Área mínima (px²) para considerar una mancha válida (filtra ruido)
MOSTRAR_MASCARA = True # Muestra ventana extra con la máscara binaria

# ──────────────────────────────────────────────
# INICIALIZACIÓN
# ──────────────────────────────────────────────
cap = cv2.VideoCapture(ID_CAMARA)

if not cap.isOpened():
    print(f"[ERROR] No se pudo abrir la cámara con ID {ID_CAMARA}.")
    exit()

# Resolución sugerida para notebook
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Cámara conectada. Apunta a una hoja blanca con manchas negras.")
print("Teclas: [q] salir | [+/-] ajustar umbral | [m] toggle máscara | [s] guardar captura")

# Variables de estado
manchas_detectadas = 0
fps_counter = 0
fps_start = time.time()
fps_actual = 0.0


def dibujar_hud(frame, manchas, fps, umbral):
    """Dibuja el panel de información sobre el frame."""
    h, w = frame.shape[:2]

    # Fondo semitransparente para el HUD
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (320, 110), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # Textos
    fuente = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, "DETECTOR DE MANCHAS", (10, 22), fuente, 0.6, (255, 255, 255), 1)
    cv2.putText(frame, f"Manchas: {manchas}", (10, 48), fuente, 0.7, (0, 230, 255), 2)
    cv2.putText(frame, f"Umbral negro: {umbral}", (10, 72), fuente, 0.55, (180, 180, 180), 1)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 96), fuente, 0.55, (100, 200, 100), 1)

    # Indicador de estado
    color_estado = (0, 200, 80) if manchas == 0 else (0, 60, 255)
    texto_estado = "SIN MANCHAS" if manchas == 0 else f"{manchas} MANCHA{'S' if manchas > 1 else ''}"
    cv2.rectangle(frame, (w - 200, 10), (w - 10, 50), color_estado, -1)
    cv2.putText(frame, texto_estado, (w - 195, 38), fuente, 0.6, (255, 255, 255), 2)


def detectar_manchas(frame, umbral_negro, area_minima):
    """
    Detecta manchas oscuras sobre fondo claro.

    Pasos:
    1. Convertir a escala de grises.
    2. Aplicar desenfoque gaussiano para reducir ruido de sensor.
    3. Umbralizar: los píxeles oscuros (< umbral) pasan a blanco (255)
       y los claros pasan a negro (0) — imagen invertida lista para findContours.
    4. Operaciones morfológicas para limpiar pequeñas imperfecciones.
    5. Encontrar contornos y filtrar por área mínima.

    Retorna:
        contornos válidos, máscara binaria procesada.
    """
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Desenfoque suave: elimina ruido sin borrar bordes de manchas
    suavizado = cv2.GaussianBlur(gris, (7, 7), 0)

    # Umbralización: manchas negras → blanco en la máscara
    _, mascara = cv2.threshold(suavizado, umbral_negro, 255, cv2.THRESH_BINARY_INV)

    # Morfología: cierre para rellenar huecos internos, apertura para quitar ruido
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel, iterations=2)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN,  kernel, iterations=1)

    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filtrar contornos pequeños (ruido residual)
    validos = [c for c in contornos if cv2.contourArea(c) >= area_minima]

    return validos, mascara


def anotar_manchas(frame, contornos):
    """Dibuja bounding boxes, centros y etiquetas sobre cada mancha detectada."""
    for i, contorno in enumerate(contornos, 1):
        area = cv2.contourArea(contorno)
        x, y, w, h = cv2.boundingRect(contorno)
        cx, cy = x + w // 2, y + h // 2

        # Bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 60, 255), 2)

        # Cruz en el centroide
        cv2.drawMarker(frame, (cx, cy), (0, 200, 255),
                       cv2.MARKER_CROSS, 14, 2)

        # Etiqueta con número y área
        etiqueta = f"#{i}  {area:.0f}px2"
        (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        fondo_y = max(y - 6, th + 4)
        cv2.rectangle(frame, (x, fondo_y - th - 4), (x + tw + 6, fondo_y + 2), (0, 60, 255), -1)
        cv2.putText(frame, etiqueta, (x + 3, fondo_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Contorno suave encima
        cv2.drawContours(frame, [contorno], -1, (0, 140, 255), 1)


# ──────────────────────────────────────────────
# BUCLE PRINCIPAL
# ──────────────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] No se pudo leer el fotograma.")
        break

    # ── Detección ──────────────────────────────
    contornos, mascara = detectar_manchas(frame, UMBRAL_NEGRO, AREA_MINIMA)
    manchas_detectadas = len(contornos)

    # ── Anotaciones ────────────────────────────
    anotar_manchas(frame, contornos)

    # ── FPS ────────────────────────────────────
    fps_counter += 1
    if time.time() - fps_start >= 1.0:
        fps_actual = fps_counter / (time.time() - fps_start)
        fps_counter = 0
        fps_start = time.time()

    # ── HUD ────────────────────────────────────
    dibujar_hud(frame, manchas_detectadas, fps_actual, UMBRAL_NEGRO)

    # ── Mostrar ventanas ───────────────────────
    cv2.imshow("Detector de manchas negras", frame)

    if MOSTRAR_MASCARA:
        # Colorear la máscara para verla mejor (fondo negro, manchas en cian)
        mascara_color = cv2.cvtColor(mascara, cv2.COLOR_GRAY2BGR)
        mascara_color[mascara == 255] = [200, 230, 0]
        cv2.imshow("Mascara binaria", mascara_color)

    # ── Teclado ────────────────────────────────
    tecla = cv2.waitKey(1) & 0xFF

    if tecla == ord('q'):
        print("Saliendo...")
        break

    elif tecla == ord('+') or tecla == ord('='):
        UMBRAL_NEGRO = min(UMBRAL_NEGRO + 5, 254)
        print(f"Umbral: {UMBRAL_NEGRO}")

    elif tecla == ord('-'):
        UMBRAL_NEGRO = max(UMBRAL_NEGRO - 5, 1)
        print(f"Umbral: {UMBRAL_NEGRO}")

    elif tecla == ord('m'):
        MOSTRAR_MASCARA = not MOSTRAR_MASCARA
        if not MOSTRAR_MASCARA:
            cv2.destroyWindow("Mascara binaria")

    elif tecla == ord('s'):
        nombre = f"captura_{int(time.time())}.png"
        cv2.imwrite(nombre, frame)
        print(f"Captura guardada: {nombre}")

# ──────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()