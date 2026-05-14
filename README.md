# Sistema de Clasificación de Champiñones con RNA

## Descripción
Sistema de clasificación de champiñones utilizando una Red Neuronal Artificial (RNA) con una capa oculta. El sistema integra procesamiento digital de imágenes, entrenamiento de la red y aplicación en tiempo real.

## Estructura del Proyecto (POO)

El código ha sido refactorizado en una estructura orientada a objetos con los siguientes módulos:

### 1. **image_processor.py** - Clase `ImageProcessor`
Responsable del procesamiento y preprocesamiento de imágenes.

**Métodos principales:**
- `leer_imagen(path, flags)`: Lee una imagen desde archivo
- `cv2_to_tk(img, size)`: Convierte OpenCV a PhotoImage de Tkinter
- `preprocesar_imagen(img)`: Preprocesa imagen para la red neuronal
  - Redimensiona a 64x64
  - Aplica CLAHE para ecualización adaptativa
  - Extrae características con Sobel
  - Normaliza características
- `procesar_imagen_digital(img)`: Procesamiento completo con todas las etapas
  - Conversión a escala de grises
  - Suavizado Gaussiano
  - Binarización adaptativa
  - Operaciones morfológicas
  - Detección de contornos

### 2. **neural_network_trainer.py** - Clase `NeuralNetworkTrainer`
Gestiona el entrenamiento de la red neuronal artificial.

**Arquitectura:**
- Entrada: Variables según features de imagen
- Capa oculta: Activación ReLU
- Salida: 1 neurona con activación Sigmoid

**Métodos principales:**
- `cargar_dataset_manual(path_sanos, path_enfermos, preprocesar_func)`: Carga imágenes del dataset
- `split_dataset(X, Y, train_ratio)`: Divide datos en entrenamiento y prueba
- `inicializar_pesos(n_in, n_hidden, n_out)`: Inicializa pesos con Xavier initialization
- `forward(X)`: Propagación hacia adelante
- `backward(xi, ti, z1, a1, z2, yi, eta, lambda_reg)`: Retropropagación
- `entrenar(X_train, Y_train, X_test, Y_test, ...)`: Entrena la red con early stopping
- `predict(X)`: Realiza predicciones
- `guardar_pesos(path, n_in, n_hidden)`: Guarda pesos en archivo
- `cargar_pesos(path)`: Carga pesos desde archivo

**Características:**
- Regularización L2
- Early Stopping automático
- Callback para monitoreo de progreso
- Cálculo de métricas: Precisión, Recall, F1-Score, Accuracy

### 3. **mushroom_application.py** - Clase `MushroomApplication`
Realiza detección y clasificación de champiñones en imágenes.

**Métodos principales:**
- `_build_mushroom_mask(img)`: Crea máscara de detección
  - Utiliza rangos RGB y HSV
  - Elimina ruido del sustrato (marrón)
  - Aplica morfología para limpiar
- `_detect_mushroom_regions(mask, gray_eq, sat, val, mean_global)`: Detecta regiones válidas
  - Filtra por área, aspecto, circularidad
  - Valida brillo y saturación
  - Aplica propiedades de forma (solidity, extent, eccentricity)
- `_merge_nearby_mushroom_boxes(objetos_validos)`: Fusiona cajas cercanas
- `_classify_region(patch, W1, b1, W2, b2, preprocesar_func)`: Clasifica región individual
- `aplicar_clasificacion(img, W1, b1, W2, b2, preprocesar_func)`: Aplica todo el pipeline
  - Retorna imagen anotada y estadísticas

### 4. **main.py** - Clase `AppChampinones`
Interfaz gráfica principal que integra todos los módulos.

**Funcionalidades:**
- **Procesamiento Digital**: Visualiza todas las etapas del procesamiento
- **Entrenamiento RNA**: Parámetros ajustables, gráficos en tiempo real, métricas
- **Aplicación**: Conteo y clasificación en tiempo real

**Métodos principales:**
- `open_processing_window()`: Ventana de procesamiento
- `gui_procesamiento(win, content)`: Procesa imagen seleccionada
- `open_training_window()`: Ventana de entrenamiento
- `iniciar_entrenamiento()`: Ejecuta entrenamiento
- `open_application_window()`: Ventana de aplicación
- `gui_aplicacion(win, content)`: Aplica clasificación

## Cómo usar

### Ejecutar la aplicación:
```bash
python main.py
```

### Estructura de carpetas requeridas:
```
LabChampinones/
├── dataset/
│   └── entrenamiento/
│       ├── sanos/          (imágenes de champiñones sanos)
│       └── enfermos/       (imágenes de champiñones enfermos)
├── Pruebas/               (opcional: imágenes para pruebas)
├── image_processor.py
├── neural_network_trainer.py
├── mushroom_application.py
├── main.py
└── pesos_red.txt          (generado después de entrenar)
```



## Parámetros de entrenamiento

- **Tasa de aprendizaje (eta)**: 0.05 (ajustable)
- **Error mínimo**: 0.01 (ajustable)
- **Límite de épocas**: 300 (ajustable)
- **Neuronas capa oculta**: 30 (ajustable)
- **Regularización L2 (lambda)**: 0.01 (fijo)

## Dependencias

- tkinter (GUI)
- opencv-python (cv2)
- numpy
- PIL (Pillow)
- scikit-image

