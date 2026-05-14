"""
Módulo para la detección y clasificación de champiñones.
Implementa métodos de segmentación y clasificación con la red neuronal.
"""
import cv2
import numpy as np


class MushroomApplication:
    """Clase para detectar y clasificar champiñones en imágenes."""
    
    def __init__(self):
        pass
    
    @staticmethod
    def _build_mushroom_mask(img):
        """
        Pipeline mejorado: RGB → Grises → Gaussiano → Threshold/Otsu → Morfología
        
        Mejoras:
        - Contraste adaptativo (CLAHE)
        - Gaussiano para suavizado
        - Morfología AGRESIVA para eliminar ruido
        
        Returns:
            mask: Imagen binaria con champiñones detectados
            gray: Imagen en escala de grises
        """
        # 1. RGB → Grises
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 2. Mejorar contraste adaptativo (CLAHE)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        # Preservar gris puro ANTES de mezclar Sobel (nuevo)
        gray_pure = gray.copy()

        # 2.5 Sobel como complemento de bordes (30%), no dominante
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel_mag = cv2.magnitude(sobelx, sobely)
        sobel_norm = cv2.normalize(sobel_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # Brillo domina (0.70) y Sobel afina bordes (0.30)
        gray_thresh = cv2.addWeighted(gray, 0.70, sobel_norm, 0.30, 0)
        
        # 3. Gaussiano sobre imagen combinada  ← aplicar sobre gray_thresh
        gaussian = cv2.GaussianBlur(gray_thresh, (7, 7), 1.0)
        
        # 4. Threshold/Otsu
        _, mask = cv2.threshold(gaussian, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # 5. Morfología AGRESIVA para eliminar ruido del sustrato
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        
        # OPEN AGRESIVO: Elimina ruido pequeño del sustrato (3 iteraciones)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small, iterations=3)
        
        # CLOSE: Conecta regiones de champiñones que están cerca (2 iteraciones)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_medium, iterations=2)
        
        # OPEN suave: Refresca bordes sin perder el objeto
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small, iterations=1)
        
        # Dilatación suave para recuperar tamaño natural
        mask = cv2.dilate(mask, kernel_small, iterations=1)
        
        return mask, gray_pure
    
    @staticmethod
    def _detect_mushroom_regions(mask, gray):
        """
        5. Contornos: Detecta contornos en la máscara binaria
        6. Conteo: Filtra con criterios avanzados
        
        Validaciones:
        - Rango de área más restrictivo (evita ruido pequeño)
        - Intensidad alta (champiñones son blancos/claros)
        - Solidez alta (rechaza formas irregulares)
        - Circularidad (rechaza objetos alargados)
        """
        h_img, w_img = mask.shape
        
        # Rango de área MÁS RESTRICTIVO (reduce ruido)
        min_area = max(80, int((h_img * w_img) * 0.0003))  # Aumentado de 0.0001
        max_area = int((h_img * w_img) * 0.25)  # Reducido de 0.35

        objetos_validos = []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        print(f"[CONTORNOS] Encontrados: {len(contours)}, rango área: [{min_area}, {max_area}]")
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            
            # Filtro 1: Área (ahora más restrictivo)
            if area < min_area or area > max_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            
            # Filtro 2: Tamaño mínimo (aumentado)
            if w < 12 or h < 12:
                continue
            
            # Filtro 3: No ocupar la imagen completa
            if w > 0.90 * w_img or h > 0.90 * h_img:
                continue
            
            # Filtro 4: Relación de aspecto (MÁS RESTRICTIVO)
            aspect = w / float(h) if h > 0 else 0
            if aspect > 2.5 or aspect < 0.4:  # Más cercano a 1 (circular)
                continue
            
            # Filtro 5: Densidad de relleno (más estricto)
            fill_ratio = area / float(w * h) if w * h > 0 else 0
            if fill_ratio < 0.50:  # Aumentado de 0.30
                continue
            
            # Filtro 6: Circularidad (aumentado threshold)
            perimeter = cv2.arcLength(cnt, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                if circularity < 0.60:  # Aumentado de 0.45
                    continue
            
            # Filtro 7: Solidez (AUMENTADO - rechazan formas irregulares)
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area > 0:
                solidity = area / hull_area
                if solidity < 0.75:  # Aumentado de 0.65
                    continue
            
            # Filtro 8: Intensidad local (MUCHO MÁS RESTRICTIVO)
            patch = gray[y:y+h, x:x+w]
            patch_mean = np.mean(patch) if patch.size > 0 else 0
            patch_std = np.std(patch) if patch.size > 0 else 0
            
            # Champiñones son MUY CLAROS (>140)
            if patch_mean < 140:
                continue
            
            # Baja varianza en intensidad (champiñones son uniformes)
            if patch_std > 40:
                continue
            
            objetos_validos.append((x, y, w, h, cnt))

        print(f"[CONTEO] Objetos válidos pre-merge: {len(objetos_validos)}")
        
        # Merge y retorno
        merged = MushroomApplication._merge_nearby_mushroom_boxes(objetos_validos)
        print(f"[CONTEO] Objetos finales post-merge: {len(merged)}")
        return merged
    
    @staticmethod
    def _merge_nearby_mushroom_boxes(objetos_validos):
        """
        Fusiona cajas de detección cercanas para evitar duplicados.
        Algoritmo AGRESIVO para eliminar solapamientos.
        """
        if not objetos_validos:
            return objetos_validos
        
        if len(objetos_validos) == 1:
            return objetos_validos

        boxes = [{'x': x, 'y': y, 'w': w, 'h': h, 'cnt': cnt, 'idx': i} 
                 for i, (x, y, w, h, cnt) in enumerate(objetos_validos)]
        
        # Merge iterativo AGRESIVO
        changed = True
        iterations = 0
        while changed and iterations < 10:
            iterations += 1
            changed = False
            merged_boxes = []
            used = set()
            
            for i, box_a in enumerate(boxes):
                if i in used:
                    continue
                
                merged = box_a.copy()
                
                for j, box_b in enumerate(boxes):
                    if i >= j or j in used:
                        continue
                    
                    # Calcular IOU
                    x1_a, y1_a = box_a['x'], box_a['y']
                    x2_a, y2_a = x1_a + box_a['w'], y1_a + box_a['h']
                    
                    x1_b, y1_b = box_b['x'], box_b['y']
                    x2_b, y2_b = x1_b + box_b['w'], y1_b + box_b['h']
                    
                    # Intersection
                    xi1 = max(x1_a, x1_b)
                    yi1 = max(y1_a, y1_b)
                    xi2 = min(x2_a, x2_b)
                    yi2 = min(y2_a, y2_b)
                    
                    if xi2 > xi1 and yi2 > yi1:
                        inter_area = (xi2 - xi1) * (yi2 - yi1)
                    else:
                        inter_area = 0
                    
                    # Union
                    area_a = box_a['w'] * box_a['h']
                    area_b = box_b['w'] * box_b['h']
                    union_area = area_a + area_b - inter_area
                    
                    iou = inter_area / union_area if union_area > 0 else 0
                    
                    # Distancia entre centros
                    cx_a = x1_a + box_a['w'] / 2.0
                    cy_a = y1_a + box_a['h'] / 2.0
                    cx_b = x1_b + box_b['w'] / 2.0
                    cy_b = y1_b + box_b['h'] / 2.0
                    
                    dist = np.sqrt((cx_a - cx_b) ** 2 + (cy_a - cy_b) ** 2)
                    max_dim = max(box_a['w'], box_a['h'], box_b['w'], box_b['h'])
                    
                    # CRITERIOS AGRESIVOS para fusionar:
                    # 1. Solapamiento directo > 10%
                    # 2. Solapamiento > 5% Y cercanos (dist < max_dim)
                    # 3. MUY CERCANOS aunque no se toquen
                    if (iou > 0.10 or 
                        (iou > 0.05 and dist < 1.2 * max_dim) or
                        (iou > 0 and dist < 0.8 * max_dim)):
                        
                        merged['x'] = min(x1_a, x1_b)
                        merged['y'] = min(y1_a, y1_b)
                        merged['w'] = max(x2_a, x2_b) - merged['x']
                        merged['h'] = max(y2_a, y2_b) - merged['y']
                        used.add(j)
                        changed = True
                
                merged_boxes.append(merged)
                used.add(i)
            
            boxes = merged_boxes
        
        print(f"[MERGE] {iterations} iteraciones para convergencia")
        return [(b['x'], b['y'], b['w'], b['h'], b['cnt']) for b in boxes]
    
    @staticmethod
    def _classify_region(patch, W1, b1, W2, b2, preprocesar_func):
        """
        Clasifica una región como sano o enfermo.
        Incluye validación de tamaño de patch.
        """
        try:
            if patch is None or patch.size == 0:
                return None
            
            # Validar dimensiones mínimas
            h_patch, w_patch = patch.shape[:2]
            if h_patch < 8 or w_patch < 8:
                return None
                
            patch_res = preprocesar_func(patch)
            if patch_res is None:
                return None
            
            # Validar que las características coincidan con la red
            if patch_res.shape[0] != W1.shape[1]:
                return None

            # Forward propagation
            xi = patch_res.reshape(-1, 1)
            z1 = np.dot(W1, xi) + b1
            a1 = np.maximum(0, z1)  # ReLU
            z2 = np.dot(W2, a1) + b2
            y_score = float(1 / (1 + np.exp(-np.clip(z2.item(), -500, 500))))

            # Clasificación
            if y_score > 0.5:
                return "Enfermo", (0, 0, 255), y_score
            return "Sano", (0, 255, 0), y_score
        except Exception as e:
            print(f"[ERROR] Error al clasificar región: {e}")
            return None
    
    TARGET_SIZE = (512, 512)   # ← tamaño único de referencia para la red neuronal

    def aplicar_clasificacion(self, img, W1, b1, W2, b2, preprocesar_func):
        """
        Pipeline completo: Detección → Conteo → Clasificación con Red Neuronal
        
        RGB → Grises → Gaussiano → Threshold/Otsu → Morfología → Contornos → Conteo → Clasificación
        
        Args:
            img: Imagen original (BGR)
            W1, b1, W2, b2: Pesos de la red neuronal
            preprocesar_func: Función de preprocesamiento
            
        Returns:
            Tupla con (imagen_anotada, estadísticas)
        """
        img = cv2.resize(img, self.TARGET_SIZE, interpolation=cv2.INTER_AREA)
        orig = img.copy()
        
        # Pipeline de detección
        print("\n" + "="*60)
        print("[PIPELINE] Iniciando detección y clasificación de champiñones")
        print("="*60)
        
        mask, gray = self._build_mushroom_mask(img)
        objetos_validos = self._detect_mushroom_regions(mask, gray)
        
        # Clasificación
        objetos_clasificados = []
        
        print(f"[CLASIFICACIÓN] Iniciando clasificación de {len(objetos_validos)} objetos...")
        
        for idx, (x, y, w, h, cnt) in enumerate(objetos_validos):
            patch = orig[y:y+h, x:x+w]
            resultado = self._classify_region(patch, W1, b1, W2, b2, preprocesar_func)
            if resultado is None:
                continue
            label_text, color, y_score = resultado
            objetos_clasificados.append((x, y, w, h, label_text, color, y_score))

        # Estadísticas detalladas
        sanos = sum(1 for _, _, _, _, obj_label, _, _ in objetos_clasificados if obj_label == "Sano")
        enfermos = sum(1 for _, _, _, _, obj_label, _, _ in objetos_clasificados if obj_label == "Enfermo")
        total_clasificados = len(objetos_clasificados)
        
        # Confianza por categoría
        confianza_sanos = [(1 - score) * 100 for _, _, _, _, obj_label, _, score in objetos_clasificados if obj_label == "Sano"]
        confianza_enfermos = [score * 100 for _, _, _, _, obj_label, _, score in objetos_clasificados if obj_label == "Enfermo"]
        
        conf_sanos_prom = np.mean(confianza_sanos) if confianza_sanos else 0
        conf_enfermos_prom = np.mean(confianza_enfermos) if confianza_enfermos else 0
        
        # Anotación de imagen
        for idx, (x, y, w, h, obj_label, color, score) in enumerate(objetos_clasificados, 1):
            confidence = (1 - score) * 100 if obj_label == "Sano" else score * 100
            
            # Rectángulo del bounding box
            cv2.rectangle(orig, (x, y), (x+w, y+h), color, 2)
            
            # Etiqueta con fondo
            label_str = f"{idx}: {obj_label} ({confidence:.0f}%)"
            (text_w, text_h), baseline = cv2.getTextSize(label_str, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            
            # Posición de la etiqueta
            label_y = max(y - 8, text_h + 8)
            
            # Fondo de la etiqueta
            cv2.rectangle(orig, (x, label_y - text_h - 8), (x + text_w + 8, label_y + 2), color, -1)
            
            # Texto
            cv2.putText(orig, label_str, (x + 4, label_y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            
            print(f"  [{idx}] {obj_label:8s} | Confianza: {confidence:6.1f}% | Bbox: ({x:4d}, {y:4d}, {w:4d}x{h:4d})")
        
        # Estadísticas finales
        estadisticas = {
            'total_clasificados': total_clasificados,
            'sanos': sanos,
            'enfermos': enfermos,
            'conf_sanos': conf_sanos_prom,
            'conf_enfermos': conf_enfermos_prom,
            'w_img': orig.shape[1],
            'h_img': orig.shape[0]
        }
        
        # Resumen en pantalla
        print("\n" + "-"*60)
        print(f"[RESULTADO] TOTAL: {total_clasificados:3d} | SANOS: {sanos:3d} | ENFERMOS: {enfermos:3d}")
        print(f"[CONFIANZA] Sanos: {conf_sanos_prom:.1f}% | Enfermos: {conf_enfermos_prom:.1f}%")
        print("-"*60 + "\n")
        
        return orig, estadisticas
