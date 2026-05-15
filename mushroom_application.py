"""
Módulo de Aplicación de Detección y Clasificación de Champiñones.
Pipeline optimizado siguiendo el flujo:
1. Captura de imagen → 2. Preprocesamiento → 3. Normalización de iluminación
4. Augmentations → 5. Etiquetado → 6. Entrenamiento YOLOv8-seg (futuro)
7. Inferencia → 8. Postprocesamiento → 9. Filtrado geométrico
10. Conteo final → 11. Clasificación
"""
import cv2
import numpy as np
from typing import Tuple, List, Dict, Optional


class MushroomApplication:
    """Aplicación completa de detección y clasificación de champiñones."""
    
    TARGET_SIZE = (512, 512)
    
    def __init__(self):
        self.yolo_model = None  # Placeholder para YOLOv8-seg futuro
    
    # ==================== 1. CAPTURA DE IMAGEN ====================
    @staticmethod
    def capture_image(image_path: str) -> Optional[np.ndarray]:
        """Captura/carga imagen desde archivo."""
        img = cv2.imread(image_path)
        if img is None:
            return None
        return cv2.resize(img, MushroomApplication.TARGET_SIZE, interpolation=cv2.INTER_AREA)
    
    # ==================== 2. PREPROCESAMIENTO OPENCV ====================
    @staticmethod
    def preprocess_opencv(img: np.ndarray) -> np.ndarray:
        """Preprocesamiento básico con OpenCV."""
        # Convertir a escala de grises
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Aplicar Gaussiano suave
        gray = cv2.GaussianBlur(gray, (5, 5), 1.0)
        
        return gray
    
    # ==================== 3. NORMALIZACIÓN DE ILUMINACIÓN ====================
    @staticmethod
    def normalize_illumination(gray: np.ndarray) -> np.ndarray:
        """Normalización avanzada de iluminación con CLAHE + Bilateral."""
        # CLAHE: Contraste adaptativo local limitado
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Bilateral: Suaviza manteniendo bordes
        bilateral = cv2.bilateralFilter(enhanced, 9, 75, 75)
        
        # Normalización a [0, 1]
        normalized = bilateral.astype(np.float32) / 255.0
        
        return normalized
    
    # ==================== 4. AUGMENTATIONS ====================
    @staticmethod
    def apply_augmentations(img: np.ndarray, apply_transforms: bool = True) -> np.ndarray:
        """Aplica augmentaciones a la imagen para robustez."""
        if not apply_transforms:
            return img
        
        h, w = img.shape[:2]
        
        # Rotación aleatoria suave (-10, 10)
        angle = np.random.uniform(-10, 10)
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        
        # Flip horizontal aleatorio
        if np.random.rand() > 0.5:
            img = cv2.flip(img, 1)
        
        # Ruido Gaussiano suave
        noise = np.random.normal(0, 0.01, img.shape)
        img = np.clip(img + noise, 0, 1)
        
        # Cambio de brillo aleatorio
        brightness = np.random.uniform(0.9, 1.1)
        img = np.clip(img * brightness, 0, 1)
        
        return img
    
    # ==================== 5. ETIQUETADO (PLACEHOLDER) ====================
    @staticmethod
    def label_dataset(images: List[np.ndarray], labels: List[int]) -> Tuple[List, List]:
        """Placeholder para etiquetado de dataset."""
        # En uso real, esto interactuaría con interfaz de anotación
        return images, labels
    
    # ==================== 6. ENTRENAMIENTO YOLOV8-SEG (FUTURO) ====================
    def train_yolov8_seg(self, dataset_path: str, epochs: int = 100) -> Optional[object]:
        """
        Placeholder para entrenamiento de YOLOv8-seg.
        Implementar cuando se integre ultralytics.
        """
        try:
            from ultralytics import YOLO
            model = YOLO('yolov8m-seg.pt')
            results = model.train(
                data=dataset_path,
                epochs=epochs,
                imgsz=512,
                device=0
            )
            self.yolo_model = model
            return model
        except ImportError:
            print("[WARN] ultralytics no disponible, usando detector OpenCV")
            return None
    
    # ==================== 7. INFERENCIA ====================
    def inference(self, img: np.ndarray) -> List[Tuple[int, int, int, int, Optional[np.ndarray]]]:
        """
        Inferencia: detecta instancias de champiñones.
        Intenta usar YOLOv8-seg si está disponible, si no usa OpenCV.
        """
        if self.yolo_model is not None:
            return self._inference_yolo(img)
        else:
            return self._inference_opencv(img)
    
    def _inference_yolo(self, img: np.ndarray) -> List[Tuple[int, int, int, int, Optional[np.ndarray]]]:
        """Inferencia con YOLOv8-seg."""
        results = self.yolo_model.predict(img, conf=0.5)
        detections = []
        for result in results:
            boxes = result.boxes.xyxy.cpu().numpy()
            masks = result.masks.data.cpu().numpy() if result.masks else None
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box)
                mask = masks[i] if masks is not None else None
                detections.append((x1, y1, x2 - x1, y2 - y1, mask))
        return detections
    
    def _inference_opencv(self, img: np.ndarray) -> List[Tuple[int, int, int, int, Optional[np.ndarray]]]:
        """Inferencia con OpenCV basada en máscaras."""
        gray = self.preprocess_opencv(img)
        normalized = self.normalize_illumination(gray)
        mask = self._build_mushroom_mask_from_normalized(normalized)
        # Convertir normalized de vuelta a uint8 para detección
        gray_for_detection = (np.clip(normalized, 0, 1) * 255).astype(np.uint8)
        objetos = self._detect_mushroom_regions(mask, gray_for_detection)
        return [(x, y, w, h, None) for x, y, w, h, _ in objetos]
    
    # ==================== 8. POSTPROCESAMIENTO OPENCV ====================
    @staticmethod
    def postprocess_opencv(img: np.ndarray, detections: List) -> np.ndarray:
        """Postprocesamiento de detecciones con OpenCV."""
        result = img.copy()
        
        for detection in detections:
            x, y, w, h = detection[:4]
            
            # Morfología de refinamiento
            # Crear pequeña ROI y aplicar operaciones
            roi = result[y:y+h, x:x+w]
            
            # Closing ligero para completar contornos
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, kernel, iterations=1)
            
            result[y:y+h, x:x+w] = roi
        
        return result
    
    # ==================== 9. FILTRADO GEOMÉTRICO ====================
    @staticmethod
    def geometric_filtering(detections: List, img_shape: Tuple) -> List:
        """
        Filtrado geométrico avanzado.
        Elimina detecciones que no cumplen criterios físicos.
        """
        h_img, w_img = img_shape[:2]
        min_area = max(50, int((h_img * w_img) * 0.0001))  # Más permisivo
        max_area = int((h_img * w_img) * 0.35)  # Aumentado
        
        filtered = []
        
        for detection in detections:
            x, y, w, h = detection[:4]
            area = w * h
            
            # Filtro 1: Área
            if area < min_area or area > max_area:
                print(f"[FILTRO] Rechazado por área: {area} (rango: [{min_area}, {max_area}])")
                continue
            
            # Filtro 2: Tamaño mínimo
            if w < 6 or h < 6:  # Reducido
                print(f"[FILTRO] Rechazado por tamaño: {w}x{h}")
                continue
            
            # Filtro 3: Relación de aspecto (cercano a 1)
            aspect = w / h if h > 0 else 0
            if aspect > 3.5 or aspect < 0.3:  # Más permisivo
                print(f"[FILTRO] Rechazado por aspect: {aspect:.2f}")
                continue
            
            # Filtro 4: Densidad
            fill_ratio = area / (w * h) if w * h > 0 else 0
            if fill_ratio < 0.35:  # Reducido
                print(f"[FILTRO] Rechazado por densidad: {fill_ratio:.2f}")
                continue
            
            # Filtro 5: Posición válida
            if w > 0.95 * w_img or h > 0.95 * h_img:
                print(f"[FILTRO] Rechazado por posición")
                continue
            
            print(f"[ACEPTADO] Detección: área={area}, aspect={aspect:.2f}, density={fill_ratio:.2f}")
            filtered.append(detection)
        
        print(f"[FILTRADO GEOMÉTRICO] {len(detections)} → {len(filtered)}")
        return filtered
    
    # ==================== 10. CONTEO FINAL ====================
    @staticmethod
    def final_count(detections: List) -> Dict:
        """Conteo final de instancias detectadas."""
        return {
            'total': len(detections),
            'detections': detections
        }
    
    # ==================== DETECCIÓN Y CONTEO RÁPIDO (Replica Training Pipeline) ====================
    @staticmethod
    def preprocess_for_mushroom_detection(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Replica el pipeline EXACTO de preprocesamiento del entrenamiento:
        1. Escala de grises
        2. Filtro Gaussiano
        3. Segmentación (threshold OTSU + morphology)
        4. Sobel (detección de bordes)
        
        Retorna:
            - sobel: Imagen de bordes para detección
            - segmentada: Imagen segmentada para análisis
        """
        # 1. Escala de grises
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 2. Filtro Gaussiano
        gaussian = cv2.GaussianBlur(gray, (5, 5), 1.0)
        
        # 3. Segmentación (threshold OTSU + morphology)
        _, segmentada = cv2.threshold(gaussian, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = np.ones((3, 3), np.uint8)
        segmentada = cv2.morphologyEx(segmentada, cv2.MORPH_CLOSE, kernel)
        
        # 4. Sobel (detección de bordes)
        sobel_x = cv2.Sobel(segmentada, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(segmentada, cv2.CV_64F, 0, 1, ksize=3)
        sobel = np.sqrt(sobel_x**2 + sobel_y**2)
        sobel = np.uint8(np.clip(sobel, 0, 255))
        
        return sobel, segmentada
    
    @staticmethod
    def detect_mushrooms_from_preprocessing(sobel: np.ndarray, segmentada: np.ndarray,
                                           min_area_ratio: float = 0.0004,
                                           max_area_ratio: float = 0.38) -> List[Tuple[int, int, int, int]]:
        """
        Detecta champiñones desde múltiples ángulos (vista superior, frontal, lateral).
        Balance entre detectar reales y evitar falsos positivos.
        
        Args:
            sobel: Imagen de bordes de Sobel
            segmentada: Imagen segmentada
            min_area_ratio: Ratio mínimo de área relativa a imagen
            max_area_ratio: Ratio máximo de área relativa a imagen
            
        Returns:
            Lista de (x, y, w, h) detectados
        """
        h_img, w_img = sobel.shape
        min_area = max(35, int((h_img * w_img) * min_area_ratio))
        max_area = int((h_img * w_img) * max_area_ratio)
        
        # CLAHE para mejorar contraste local
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        sobel_clahe = clahe.apply(sobel)
        
        # Threshold moderado - balance entre detectar y evitar ruido
        _, sobel_th = cv2.threshold(sobel_clahe, 45, 255, cv2.THRESH_BINARY)
        
        # Morfología moderada
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4))
        sobel_th = cv2.morphologyEx(sobel_th, cv2.MORPH_CLOSE, kernel, iterations=1)
        
        # Encontrar contornos
        contours, _ = cv2.findContours(sobel_th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            
            x, y, w, h = cv2.boundingRect(cnt)
            
            # Filtro 1: Tamaño mínimo (permite champiñones desde diferentes ángulos)
            if w < 8 or h < 8:
                continue
            
            # Filtro 2: Relación de aspecto (relajado para permitir vistas no frontales)
            # Vista de arriba: más circular (0.7-1.4)
            # Vista frontal: puede ser más alargado (0.4-2.5)
            # Vista lateral: puede ser muy alargado (0.2-3.5)
            aspect = w / h if h > 0 else 0
            if aspect > 3.5 or aspect < 0.28:  # Muy extremo = ruido
                continue
            
            # Filtro 3: Circularidad suave (permite formas no perfectas)
            perimeter = cv2.arcLength(cnt, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                if circularity < 0.35:  # Rechaza solo formas muy extrañas
                    continue
            
            # Filtro 4: Solidez moderada (permite contornos un poco irregulares)
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area > 0:
                solidity = area / hull_area
                if solidity < 0.55:  # Menos restrictivo para diferentes vistas
                    continue
            
            detections.append((x, y, w, h))
        
        # Fusión moderada - evita duplicados pero mantiene detectados reales
        merged = MushroomApplication._merge_nearby_detections(detections, iou_threshold=0.28)
        return merged
    
    @staticmethod
    def _merge_nearby_detections(detections: List[Tuple[int, int, int, int]],
                                iou_threshold: float = 0.35) -> List[Tuple[int, int, int, int]]:
        """
        Fusiona detecciones cercanas (overlap > iou_threshold).
        Muy agresivo para eliminar duplicados del mismo champiñón.
        
        Args:
            detections: Lista de (x, y, w, h)
            iou_threshold: Threshold de IoU para fusión (0.35 es bastante agresivo)
            
        Returns:
            Lista de detecciones fusionadas
        """
        if len(detections) <= 1:
            return detections
        
        # Ordenar por área (mayor primero) para mantener las mejor detectadas
        boxes = sorted(
            [{'x': x, 'y': y, 'w': w, 'h': h, 'area': w*h} for x, y, w, h in detections],
            key=lambda b: b['area'],
            reverse=True
        )
        
        # Iterar agresivamente hasta no haya cambios
        changed = True
        iterations = 0
        max_iterations = 20  # Más iteraciones para fusión completa
        
        while changed and iterations < max_iterations:
            changed = False
            iterations += 1
            merged = []
            used = set()
            
            for i, box_a in enumerate(boxes):
                if i in used:
                    continue
                
                merged_box = box_a.copy()
                
                for j, box_b in enumerate(boxes[i+1:], i+1):
                    if j in used:
                        continue
                    
                    x1a, y1a = box_a['x'], box_a['y']
                    x2a, y2a = x1a + box_a['w'], y1a + box_a['h']
                    
                    x1b, y1b = box_b['x'], box_b['y']
                    x2b, y2b = x1b + box_b['w'], y1b + box_b['h']
                    
                    # Calcular IoU
                    xi1 = max(x1a, x1b)
                    yi1 = max(y1a, y1b)
                    xi2 = min(x2a, x2b)
                    yi2 = min(y2a, y2b)
                    
                    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
                    union_area = box_a['w'] * box_a['h'] + box_b['w'] * box_b['h'] - inter_area
                    iou = inter_area / union_area if union_area > 0 else 0
                    
                    # Si se solapan significativamente, fusionar
                    if iou > iou_threshold:
                        # Expandir caja para incluir ambas
                        merged_box['x'] = min(x1a, x1b)
                        merged_box['y'] = min(y1a, y1b)
                        merged_box['w'] = max(x2a, x2b) - merged_box['x']
                        merged_box['h'] = max(y2a, y2b) - merged_box['y']
                        merged_box['area'] = merged_box['w'] * merged_box['h']
                        used.add(j)
                        changed = True
                
                merged.append(merged_box)
                used.add(i)
            
            boxes = merged
        
        return [(b['x'], b['y'], b['w'], b['h']) for b in boxes]
    
    def detect_and_count_mushrooms(self, img: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Pipeline RÁPIDO y SENCILLO de detección y conteo de champiñones.
        Replica el tratamiento de imágenes del entrenamiento.
        
        Flujo:
        1. Preprocesamiento (mismo del entrenamiento)
        2. Detección de contornos en Sobel
        3. Conteo y anotación
        
        Args:
            img: Imagen BGR original
            
        Returns:
            - Imagen anotada
            - Dict con estadísticas de conteo
        """
        # Redimensionar
        img = cv2.resize(img, self.TARGET_SIZE, interpolation=cv2.INTER_AREA)
        orig = img.copy()
        
        print("\n" + "="*70)
        print("[PIPELINE RÁPIDO] Iniciando detección y conteo de champiñones")
        print(f"[INFO] Tamaño imagen: {img.shape}")
        print("="*70)
        
        # 1. Preprocesamiento (replica training)
        print("[1] Preprocesamiento (replica training pipeline)...")
        sobel, segmentada = self.preprocess_for_mushroom_detection(img)
        
        # 2. Detección
        print("[2] Detectando champiñones...")
        detections = self.detect_mushrooms_from_preprocessing(sobel, segmentada)
        print(f"[INFO] {len(detections)} champiñones detectados")
        
        # 3. Anotación en imagen original
        print("[3] Anotando resultados...")
        for idx, (x, y, w, h) in enumerate(detections, 1):
            # Rectángulo con color azul (BGR)
            cv2.rectangle(orig, (x, y), (x+w, y+h), (0, 165, 255), 2)
            
            # Texto con número
            label_str = f"{idx}"
            (text_w, text_h), baseline = cv2.getTextSize(label_str, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            label_y = max(y - 8, text_h + 8)
            
            cv2.rectangle(orig, (x, label_y - text_h - 8), (x + text_w + 8, label_y + 2),
                         (0, 165, 255), -1)
            cv2.putText(orig, label_str, (x + 4, label_y - 4),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Estadísticas
        stats = {
            'total': len(detections),
            'detections': detections,
            'method': 'training_pipeline_replica',
            'img_width': orig.shape[1],
            'img_height': orig.shape[0]
        }
        
        print("\n" + "-"*70)
        print(f"[RESULTADO] Total de champiñones detectados: {len(detections)}")
        print("-"*70 + "\n")
        
        return orig, stats
    
    # ==================== 11. CLASIFICACIÓN ====================
    @staticmethod
    def _classify_region(patch: np.ndarray, W1: np.ndarray, b1: np.ndarray,
                        W2: np.ndarray, b2: np.ndarray, 
                        preprocesar_func) -> Optional[Tuple[str, Tuple[int, int, int], float]]:
        """Clasifica región como Sano o Enfermo."""
        try:
            if patch is None or patch.size == 0:
                return None
            
            h_patch, w_patch = patch.shape[:2]
            if h_patch < 8 or w_patch < 8:
                return None
            
            patch_res = preprocesar_func(patch)
            if patch_res is None:
                return None
            
            if patch_res.shape[0] != W1.shape[1]:
                return None
            
            # Forward propagation
            xi = patch_res.reshape(-1, 1)
            z1 = np.dot(W1, xi) + b1
            a1 = np.maximum(0, z1)  # ReLU
            z2 = np.dot(W2, a1) + b2
            y_score = float(1 / (1 + np.exp(-np.clip(z2.item(), -500, 500))))
            
            if y_score > 0.5:
                return "Enfermo", (0, 0, 255), y_score
            return "Sano", (0, 255, 0), y_score
        except Exception as e:
            print(f"[ERROR] Clasificación fallida: {e}")
            return None
    
    # ==================== MÉTODOS AUXILIARES ====================
    
    @staticmethod
    def _build_mushroom_mask_from_normalized(normalized: np.ndarray) -> np.ndarray:
        """Construye máscara a partir de imagen normalizada."""
        # Convertir a uint8
        img_uint8 = (np.clip(normalized, 0, 1) * 255).astype(np.uint8)
        
        # Aplicar threshold adaptativo (mejor que Otsu para iluminación variable)
        mask = cv2.adaptiveThreshold(img_uint8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 15, 5)
        
        print(f"[MÁSCARA] Píxeles blancos en máscara: {np.sum(mask > 0)} de {mask.size}")
        
        # Morfología más suave
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        
        # OPEN suave: Elimina ruido pequeño (1 iteración)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small, iterations=1)
        
        # CLOSE: Conecta regiones cercanas (1 iteración)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_small, iterations=1)
        
        # Dilatación suave para recuperar tamaño
        mask = cv2.dilate(mask, kernel_small, iterations=1)
        
        print(f"[MÁSCARA] Después de morfología: {np.sum(mask > 0)} píxeles")
        
        return mask
    
    @staticmethod
    def _detect_mushroom_regions(mask: np.ndarray, gray: np.ndarray) -> List:
        """Detección de regiones de champiñones."""
        h_img, w_img = mask.shape
        min_area = max(60, int((h_img * w_img) * 0.0002))  # Reducido
        max_area = int((h_img * w_img) * 0.30)  # Aumentado
        
        objetos_validos = []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        print(f"[CONTORNOS] Encontrados: {len(contours)}, rango área: [{min_area}, {max_area}]")
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            
            x, y, w, h = cv2.boundingRect(cnt)
            
            if w < 8 or h < 8:  # Reducido de 12
                continue
            
            if w > 0.95 * w_img or h > 0.95 * h_img:  # Relajado de 0.90
                continue
            
            aspect = w / float(h) if h > 0 else 0
            if aspect > 3.0 or aspect < 0.33:  # Relajado
                continue
            
            fill_ratio = area / float(w * h) if w * h > 0 else 0
            if fill_ratio < 0.40:  # Reducido de 0.50
                continue
            
            perimeter = cv2.arcLength(cnt, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                if circularity < 0.50:  # Reducido de 0.60
                    continue
            
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area > 0:
                solidity = area / hull_area
                if solidity < 0.65:  # Reducido de 0.75
                    continue
            
            patch = gray[y:y+h, x:x+w]
            patch_mean = np.mean(patch) if patch.size > 0 else 0
            patch_std = np.std(patch) if patch.size > 0 else 0
            
            # Relajados los thresholds de intensidad
            if patch_mean < 100:  # Reducido de 140
                continue
            
            if patch_std > 50:  # Aumentado de 40
                continue
            
            print(f"  ✓ Válido: área={area:.0f}, intensidad={patch_mean:.1f}±{patch_std:.1f}, aspect={aspect:.2f}, circ={circularity:.2f}, solid={solidity:.2f}")
            
            objetos_validos.append((x, y, w, h, cnt))
        
        print(f"[CONTEO] Objetos válidos pre-merge: {len(objetos_validos)}")
        merged = MushroomApplication._merge_nearby_boxes(objetos_validos)
        print(f"[CONTEO] Objetos finales post-merge: {len(merged)}")
        return merged
    
    @staticmethod
    def _merge_nearby_boxes(objetos: List) -> List:
        """Fusiona cajas cercanas."""
        if len(objetos) <= 1:
            return objetos
        
        boxes = [{'x': x, 'y': y, 'w': w, 'h': h, 'cnt': cnt}
                 for x, y, w, h, cnt in objetos]
        
        changed = True
        while changed:
            changed = False
            merged = []
            used = set()
            
            for i, box_a in enumerate(boxes):
                if i in used:
                    continue
                
                merged_box = box_a.copy()
                
                for j, box_b in enumerate(boxes[i+1:], i+1):
                    if j in used:
                        continue
                    
                    x1a, y1a = box_a['x'], box_a['y']
                    x2a, y2a = x1a + box_a['w'], y1a + box_a['h']
                    
                    x1b, y1b = box_b['x'], box_b['y']
                    x2b, y2b = x1b + box_b['w'], y1b + box_b['h']
                    
                    xi1 = max(x1a, x1b)
                    yi1 = max(y1a, y1b)
                    xi2 = min(x2a, x2b)
                    yi2 = min(y2a, y2b)
                    
                    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
                    union_area = box_a['w'] * box_a['h'] + box_b['w'] * box_b['h'] - inter_area
                    iou = inter_area / union_area if union_area > 0 else 0
                    
                    if iou > 0.10:
                        merged_box['x'] = min(x1a, x1b)
                        merged_box['y'] = min(y1a, y1b)
                        merged_box['w'] = max(x2a, x2b) - merged_box['x']
                        merged_box['h'] = max(y2a, y2b) - merged_box['y']
                        used.add(j)
                        changed = True
                
                merged.append(merged_box)
                used.add(i)
            
            boxes = merged
        
        return [(b['x'], b['y'], b['w'], b['h'], b['cnt']) for b in boxes]
    
    # ==================== PIPELINE COMPLETO ====================
    
    def aplicar_clasificacion(self, img: np.ndarray, W1: np.ndarray, b1: np.ndarray,
                             W2: np.ndarray, b2: np.ndarray,
                             preprocesar_func) -> Tuple[np.ndarray, Dict]:
        """
        Pipeline completo optimizado.
        Combina todos los pasos del flujo de trabajo.
        """
        # Redimensionar imagen
        img = cv2.resize(img, self.TARGET_SIZE, interpolation=cv2.INTER_AREA)
        
        print("\n" + "="*70)
        print("[PIPELINE] Iniciando detección y clasificación de champiñones")
        print(f"[INFO] Tamaño imagen: {img.shape}")
        print("="*70)
        
        # 1. Captura (ya hecha)
        orig = img.copy()
        
        # 2. Preprocesamiento
        print("[2] Preprocesamiento OpenCV...")
        gray = self.preprocess_opencv(img)
        
        # 3. Normalización de iluminación
        print("[3] Normalizando iluminación...")
        normalized = self.normalize_illumination(gray)
        
        # 4. Augmentations (solo para entrenamiento, no en inferencia)
        print("[4] Aplicando augmentations...")
        normalized = self.apply_augmentations(normalized, apply_transforms=False)
        
        # 7. Inferencia
        print("[7] Realizando inferencia...")
        detections = self.inference(img)
        print(f"[INFO] Detecciones antes de filtrado: {len(detections)}")
        
        # 8. Postprocesamiento
        print("[8] Postprocesamiento...")
        # El postprocesamiento se aplica durante visualización
        
        # 9. Filtrado geométrico
        print("[9] Filtrado geométrico...")
        detections = self.geometric_filtering(detections, img.shape)
        print(f"[INFO] Detecciones después de filtrado: {len(detections)}")
        
        # 10. Conteo final
        print("[10] Conteo final...")
        count_stats = self.final_count(detections)
        
        # 11. Clasificación
        print("[11] Clasificando objetos...")
        objetos_clasificados = []
        
        for idx, (x, y, w, h, _) in enumerate(detections):
            patch = orig[y:y+h, x:x+w]
            resultado = self._classify_region(patch, W1, b1, W2, b2, preprocesar_func)
            if resultado is not None:
                label, color, score = resultado
                objetos_clasificados.append((x, y, w, h, label, color, score))
        
        # Estadísticas
        sanos = sum(1 for _ , _, _, _, label, _, _ in objetos_clasificados if label == "Sano")
        enfermos = sum(1 for _, _, _, _, label, _, _ in objetos_clasificados if label == "Enfermo")
        
        confianza_sanos = [(1 - s) * 100 for _, _, _, _, label, _, s in objetos_clasificados if label == "Sano"]
        confianza_enfermos = [s * 100 for _, _, _, _, label, _, s in objetos_clasificados if label == "Enfermo"]
        
        conf_sanos_prom = np.mean(confianza_sanos) if confianza_sanos else 0
        conf_enfermos_prom = np.mean(confianza_enfermos) if confianza_enfermos else 0
        
        # Anotación
        for idx, (x, y, w, h, label, color, score) in enumerate(objetos_clasificados, 1):
            confidence = (1 - score) * 100 if label == "Sano" else score * 100
            
            cv2.rectangle(orig, (x, y), (x+w, y+h), color, 2)
            label_str = f"{idx}: {label} ({confidence:.0f}%)"
            (text_w, text_h), baseline = cv2.getTextSize(label_str, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            label_y = max(y - 8, text_h + 8)
            
            cv2.rectangle(orig, (x, label_y - text_h - 8), (x + text_w + 8, label_y + 2), color, -1)
            cv2.putText(orig, label_str, (x + 4, label_y - 4),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        
        estadisticas = {
            'total_clasificados': len(objetos_clasificados),
            'sanos': sanos,
            'enfermos': enfermos,
            'conf_sanos': conf_sanos_prom,
            'conf_enfermos': conf_enfermos_prom,
            'w_img': orig.shape[1],
            'h_img': orig.shape[0]
        }
        
        print("\n" + "-"*70)
        print(f"[RESULTADO] TOTAL: {len(objetos_clasificados):3d} | SANOS: {sanos:3d} | ENFERMOS: {enfermos:3d}")
        print(f"[CONFIANZA] Sanos: {conf_sanos_prom:.1f}% | Enfermos: {conf_enfermos_prom:.1f}%")
        print("-"*70 + "\n")
        
        return orig, estadisticas
