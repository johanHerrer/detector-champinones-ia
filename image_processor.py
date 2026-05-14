"""
Módulo para el procesamiento y preprocesamiento de imágenes.
Maneja conversiones, filtros, segmentación y normalización.
"""

import cv2
import numpy as np
from PIL import Image, ImageTk
import os
import pickle


class ImageProcessor:
    """Clase para el procesamiento digital de imágenes."""
    
    def __init__(self):
        pass
    
    @staticmethod
    def leer_imagen(path, flags=cv2.IMREAD_COLOR):
        """Lee una imagen desde un archivo."""
        try:
            data = np.fromfile(path, dtype=np.uint8)
            img = cv2.imdecode(data, flags)
            return img
        except Exception:
            return None
    
    @staticmethod
    def cv2_to_tk(img, size=None):
        """Convierte imagen OpenCV a PhotoImage de Tkinter."""
        if img is None:
            return None
        if len(img.shape) == 2:
            pil_img = Image.fromarray(img)
        else:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
        if size:
            resample = getattr(Image, 'Resampling', Image).LANCZOS if hasattr(Image, 'Resampling') else Image.LANCZOS
            pil_img = pil_img.resize(size, resample)
        return ImageTk.PhotoImage(pil_img)
    
    @staticmethod
    def convertir_grises(img):
        """Convierte imagen a escala de grises."""
        if img is None:
            return None
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    
    @staticmethod
    def filtro_gaussiano(img, kernel_size=5):
        """Aplica filtro Gaussiano."""
        if img is None:
            return None
        return cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)
    
    @staticmethod
    def deteccion_bordes_sobel(img):
        """Detecta bordes usando Sobel."""
        if img is None:
            return None
        sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        sobel = np.sqrt(sobel_x**2 + sobel_y**2)
        return np.uint8(np.clip(sobel, 0, 255))
    
    @staticmethod
    def normalizar_imagen(img):
        """Normaliza imagen a rango [-1, 1]."""
        if img is None:
            return None
        norm = img.astype(np.float32) / 255.0
        if np.std(norm) > 1e-8:
            norm = (norm - norm.mean()) / norm.std()
            norm = np.clip(norm, -1.0, 1.0)
        return norm
    
    @staticmethod
    def preprocesar_imagen(img):
        """
        Preprocesa una imagen para la red neuronal siguiendo el pipeline exacto:
        1. Escala de grises
        2. Filtro Gaussiano
        3. Segmentación (threshold + morphology)
        4. Sobel (detección de bordes)
        5. Resize (64x64)
        6. Normalización [0,1]
        7. Flatten
        """
        if img is None:
            return None

        # 1. Escala de grises
        gray = ImageProcessor.convertir_grises(img)
        
        # 2. Filtro Gaussiano
        gaussian = ImageProcessor.filtro_gaussiano(gray, kernel_size=5)
        
        # 3. Segmentación
        _, segmentada = cv2.threshold(gaussian, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        segmentada = cv2.morphologyEx(segmentada, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        
        # 4. Sobel (detección de bordes)
        sobel = ImageProcessor.deteccion_bordes_sobel(segmentada)
        
        # 5. Resize (64x64)
        resized = cv2.resize(sobel, (64, 64), interpolation=cv2.INTER_AREA)
        
        # 6. Normalización [0,1]
        normalizado = resized.astype(np.float32) / 255.0
        
        # 7. Flatten
        return normalizado.flatten()
    
    @staticmethod
    def procesar_imagen_digital(img):
        """
        Realiza procesamiento digital completo para visualización.
        Retorna los 4 filtros principales: Original, Grises, Gaussiano, Sobel, Normalización
        """
        if img is None:
            return None
        
        # Filtro 0: Imagen original
        original = img.copy()
        
        # Filtro 1: Convertir a grises
        gray = ImageProcessor.convertir_grises(img)
        
        # Filtro 2: Filtro Gaussiano
        gaussian = ImageProcessor.filtro_gaussiano(gray, kernel_size=5)
        
        # Filtro 3: Detección de bordes (Sobel)
        sobel = ImageProcessor.deteccion_bordes_sobel(gaussian)
        
        # Filtro 4: Normalización
        normalizado = ImageProcessor.normalizar_imagen(sobel)
        normalizado_uint8 = (normalizado * 255).astype(np.uint8)
        
        return [original, gray, gaussian, sobel, normalizado_uint8]

    @staticmethod
    def procesar_dataset_completo(path_sanos, path_enfermos, output_path):
        """
        Procesa todo el dataset una sola vez y lo guarda en un archivo pickle.
        También guarda las imágenes preprocesadas en carpetas locales para visualización.
        Retorna: X (array de características), Y (array de etiquetas)
        """
        X = []
        Y = []
        
        # Crear carpeta para imágenes preprocesadas
        base_dir = os.path.dirname(output_path)
        processed_images_dir = os.path.join(base_dir, "imagenes_preprocesadas")
        sanos_dir = os.path.join(processed_images_dir, "sanos")
        enfermos_dir = os.path.join(processed_images_dir, "enfermos")
        
        os.makedirs(sanos_dir, exist_ok=True)
        os.makedirs(enfermos_dir, exist_ok=True)
        
        # Procesar imágenes sanas (etiqueta 0)
        sano_count = 0
        if os.path.isdir(path_sanos):
            for filename in os.listdir(path_sanos):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    filepath = os.path.join(path_sanos, filename)
                    img = ImageProcessor.leer_imagen(filepath)
                    if img is not None:
                        features = ImageProcessor.preprocesar_imagen(img)
                        if features is not None:
                            X.append(features)
                            Y.append(0)
                            
                            # Guardar imagen preprocesada
                            processed_img = (features * 255).astype(np.uint8)
                            processed_img_reshaped = processed_img.reshape((64, 64))
                            output_file = os.path.join(sanos_dir, f"sano_{sano_count:04d}.png")
                            cv2.imwrite(output_file, processed_img_reshaped)
                            sano_count += 1
        
        # Procesar imágenes enfermas (etiqueta 1)
        enfermo_count = 0
        if os.path.isdir(path_enfermos):
            for filename in os.listdir(path_enfermos):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    filepath = os.path.join(path_enfermos, filename)
                    img = ImageProcessor.leer_imagen(filepath)
                    if img is not None:
                        features = ImageProcessor.preprocesar_imagen(img)
                        if features is not None:
                            X.append(features)
                            Y.append(1)

                            # Guardar imagen preprocesada
                            processed_img = (features * 255).astype(np.uint8)
                            processed_img_reshaped = processed_img.reshape((64, 64))
                            output_file = os.path.join(enfermos_dir, f"enfermo_{enfermo_count:04d}.png")
                            cv2.imwrite(output_file, processed_img_reshaped)
                            enfermo_count += 1
        
        # Convertir a arrays numpy
        X = np.array(X, dtype=np.float32)
        Y = np.array(Y, dtype=np.uint8)
        
        # Guardar el dataset procesado
        datos = {'X': X, 'Y': Y}
        with open(output_path, 'wb') as f:
            pickle.dump(datos, f)

        return X, Y

    @staticmethod
    def cargar_dataset_procesado(output_path):
        """
        Carga el dataset preprocesado desde un archivo pickle.
        Retorna: X (array de características), Y (array de etiquetas)
        """
        if not os.path.exists(output_path):
            return None, None
        
        with open(output_path, 'rb') as f:
            datos = pickle.load(f)
        
        return datos['X'], datos['Y']

