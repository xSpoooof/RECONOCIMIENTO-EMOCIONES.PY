import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import os
import logging

# --- CONFIGURACIÓN PARA SILENCIAR TENSORFLOW ---
# Suprime la mayoría de los mensajes de TensorFlow, incluyendo los '1/1 ━━━━━━━━...'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
logging.getLogger('tensorflow').setLevel(logging.FATAL)

# --- DEFINICIONES CONSTANTES ---

# Las 7 emociones que maneja el modelo estándar FER-2013
EMOTIONS = ['Enojo', 'Asco', 'Miedo', 'Felicidad', 'Tristeza', 'Sorpresa', 'Neutral']

# La ruta ABSOLUTA de tu modelo.
MODEL_PATH = 'C:/Users/spoof/Documents/PYTHON PROGRAMAS/Reconocimiento Emociones/Data/emotion_model.h5' 

REQUIRED_SIZE = (48, 48) # Tamaño de imagen requerido por el modelo CNN
# Umbral de confianza para el color de la caja. Muestra en verde si es mayor a 40%.
COLOR_THRESHOLD = 40 

# --- Función para cargar emojis ---
def emotionImage(emotion):
    # Nota: Esta función asume que los emojis están en una carpeta 'Emojis' 
    if emotion == 'Felicidad': image_file = 'felicidad.jpeg'
    elif emotion == 'Enojo': image_file = 'enojo.jpeg'
    elif emotion == 'Sorpresa': image_file = 'sorpresa.jpeg'
    elif emotion == 'Tristeza': image_file = 'tristeza.jpeg'
    elif emotion == 'Miedo': image_file = 'miedo.jpeg'
    elif emotion == 'Asco': image_file = 'asco.jpeg'
    elif emotion == 'Neutral': image_file = 'neutral.jpeg'
    else: return np.zeros((480, 300, 3), dtype=np.uint8) 

    image_path = os.path.join('Emojis', image_file)
    image = cv2.imread(image_path)
    
    # Si la imagen no carga, devuelve un frame negro
    return image if image is not None else np.zeros((480, 300, 3), dtype=np.uint8)

# --------------------------------------------------------------------------------
# Carga del modelo CNN
# --------------------------------------------------------------------------------
print(f"Cargando modelo CNN desde: {MODEL_PATH}...")
try:
    # Intenta cargar el modelo con el parámetro compile=False para evitar problemas de compatibilidad
    cnn_model = load_model(MODEL_PATH, compile=False) 
    print("Modelo CNN cargado exitosamente. Iniciando cámara.")
except Exception as e:
    print(f"ERROR: No se pudo cargar el modelo CNN.")
    print(f"Asegúrate de que el archivo '{os.path.basename(MODEL_PATH)}' esté en la ruta especificada.")
    print(e)
    exit()
# --------------------------------------------------------------------------------

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
faceClassif = cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')

while True:
    ret, frame = cap.read()
    if not ret: break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    frame_height, frame_width, _ = frame.shape
    # Inicializar con un frame negro a la derecha 
    nFrame = cv2.hconcat([frame, np.zeros((frame_height, 300, 3), dtype=np.uint8)])

    faces = faceClassif.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        
        # 1. Pre-procesamiento del rostro para la CNN
        rostro = gray[y:y + h, x:x + w]
        rostro = cv2.resize(rostro, REQUIRED_SIZE, interpolation=cv2.INTER_AREA)
        rostro = rostro.astype("float") / 255.0         
        rostro = np.expand_dims(rostro, axis=0)          
        rostro = np.expand_dims(rostro, axis=-1)         

        # 2. PREDICCIÓN CON LA CNN
        # 'verbose=0' silencia el output de la predicción en la consola
        preds = cnn_model.predict(rostro, verbose=0)[0] 
        i = np.argmax(preds)
        emotion_label = EMOTIONS[i]
        confidence = preds[i] * 100

        # 3. Mostrar el resultado (LÓGICA MODIFICADA)
        text = f"{emotion_label}: {confidence:.2f}%"
        
        # Establecer el color: Verde si la confianza es alta, Rojo si es baja (indicando sesgo)
        color = (0, 255, 0) if confidence > COLOR_THRESHOLD else (0, 0, 255) 

        # Dibuja el texto de la emoción y el recuadro SIEMPRE (usando la máxima probabilidad)
        cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        
        # Obtener y redimensionar el emoji
        image_emoji = emotionImage(emotion_label)
        # Redimensionar la imagen del emoji para que encaje en el espacio auxiliar
        image_emoji_resized = cv2.resize(image_emoji, (300, frame_height))
        
        # Unir frames
        nFrame = cv2.hconcat([frame, image_emoji_resized])

    cv2.imshow('Deteccion de Emociones (CNN)', nFrame)
    k = cv2.waitKey(1)
    if k == 27:
        break

cap.release()
cv2.destroyAllWindows()