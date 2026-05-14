"""
Módulo para el entrenamiento de la red neuronal artificial.
Implementa una red con una capa oculta con activación ReLU usando cálculos manuales.
"""

import numpy as np
import os
import math


class NeuralNetworkTrainer:
    """Clase para entrenar y gestionar la red neuronal con cálculos manuales."""
    
    def __init__(self):
        self.W1 = None
        self.b1 = None
        self.W2 = None
        self.b2 = None
        self.training_cancelled = False
    
    @staticmethod
    def matrix_multiply(A, B, use_bias=None):
        """Multiplicación manual de matrices A x B."""
        rows_A, cols_A = len(A), len(A[0])
        rows_B, cols_B = len(B), len(B[0])
        result = [[0.0 for _ in range(cols_B)] for _ in range(rows_A)]
        
        for i in range(rows_A):
            for j in range(cols_B):
                for k in range(cols_A):
                    result[i][j] += A[i][k] * B[k][j]
                if use_bias:
                    result[i][j] += use_bias[j]
        
        return result
    
    @staticmethod
    def sigmoid(x):
        """Sigmoid manual con clipping para evitar overflow."""
        if x > 500:
            return 1.0
        if x < -500:
            return 0.0
        try:
            return 1.0 / (1.0 + math.exp(-x))
        except:
            return 0.5
    
    @staticmethod
    def relu(x):
        """ReLU manual."""
        return max(0.0, x)
    
    @staticmethod
    def sum_list(lst):
        """Suma manual de lista."""
        return sum(lst) if lst else 0.0
    
    @staticmethod
    def mean_list(lst):
        """Media manual de lista."""
        return NeuralNetworkTrainer.sum_list(lst) / len(lst) if lst else 0.0
    
    @staticmethod
    def matrix_to_list(matrix):
        """Convierte matriz anidada a lista plana."""
        result = []
        for row in matrix:
            if isinstance(row, list):
                result.extend(row)
            else:
                result.append(row)
        return result
    
    @staticmethod
    def list_to_matrix(lst, rows, cols):
        """Convierte lista a matriz."""
        return [lst[i*cols:(i+1)*cols] for i in range(rows)]
    
    def cargar_dataset_manual(self, path_sanos, path_enfermos, preprocesar_func):
        """
        Carga imágenes desde directorios.
        """
        from image_processor import ImageProcessor
        
        X, Y = [], []
        for path, label in [(path_sanos, 0), (path_enfermos, 1)]:  
            for file in os.listdir(path):
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    img = ImageProcessor.leer_imagen(os.path.join(path, file), 1)
                    if img is None:
                        continue
                    img_res = preprocesar_func(img)
                    if img_res is None:
                        continue
                    X.append(img_res)
                    Y.append(label)
        return np.array(X, dtype=np.float32), np.array(Y, dtype=np.uint8)
    
    @staticmethod
    def split_dataset(X, Y, train_ratio=0.7):
        """Divide el dataset en entrenamiento y prueba."""
        n = len(X)
        indices = list(range(n))
        np.random.shuffle(indices)
        split = int(n * train_ratio)
        train_idx = indices[:split]
        test_idx = indices[split:]
        return X[train_idx].astype(np.float32), Y[train_idx].astype(np.uint8), X[test_idx].astype(np.float32), Y[test_idx].astype(np.uint8)
    
    def inicializar_pesos(self, n_in, n_hidden, n_out):
        """Inicializa los pesos con Xavier initialization."""
        scale1 = math.sqrt(2.0 / n_in)
        self.W1 = [[np.random.randn() * scale1 for _ in range(n_in)] for _ in range(n_hidden)]
        self.b1 = [[0.01] for _ in range(n_hidden)]
        
        scale2 = math.sqrt(2.0 / n_hidden)
        self.W2 = [[np.random.randn() * scale2 for _ in range(n_hidden)] for _ in range(n_out)]
        self.b2 = [[0.0] for _ in range(n_out)]
    
    def forward_manual(self, X_list):
        """Forward pass manual con listas."""
        batch_size = len(X_list)
        z1 = []
        a1 = []
        
        for x in X_list:
            z1_row = [0.0] * len(self.W1)
            a1_row = [0.0] * len(self.W1)
            
            for i, w_row in enumerate(self.W1):
                z1_val = self.b1[i][0]
                for j, w_val in enumerate(w_row):
                    z1_val += w_val * x[j]
                z1_row[i] = z1_val
                a1_row[i] = self.relu(z1_val)
            
            z1.append(z1_row)
            a1.append(a1_row)
        
        z2 = []
        y = []
        for a1_row in a1:
            z2_val = self.b2[0][0]
            for j, w_val in enumerate(self.W2[0]):
                z2_val += w_val * a1_row[j]
            z2.append([z2_val])
            y.append([self.sigmoid(z2_val)])
        
        return z1, a1, z2, y
    
    def backward_manual(self, X_batch, Y_batch, z1, a1, z2, y, eta, lambda_reg):
        """Backward pass manual con listas."""
        batch_size = len(X_batch)
        
        error_total = 0.0
        for i, y_val in enumerate(y):
            error = y_val[0] - Y_batch[i]
            error_total += error * error
        
        dW2 = [[0.0 for _ in range(len(self.W2[0]))] for _ in range(len(self.W2))]
        db2 = [0.0 for _ in range(len(self.b2))]
        
        for i, (y_val, z2_val) in enumerate(zip(y, z2)):
            dz2 = (y_val[0] - Y_batch[i]) * y_val[0] * (1.0 - y_val[0])
            db2[0] += dz2
            
            for j in range(len(self.W2[0])):
                dW2[0][j] += dz2 * a1[i][j]
        
        for j in range(len(dW2[0])):
            dW2[0][j] /= batch_size
        db2[0] /= batch_size
        
        dW1 = [[0.0 for _ in range(len(self.W1[0]))] for _ in range(len(self.W1))]
        db1 = [0.0 for _ in range(len(self.b1))]
        
        for i, (z1_row, a1_row) in enumerate(zip(z1, a1)):
            dz2 = (y[i][0] - Y_batch[i]) * y[i][0] * (1.0 - y[i][0])
            
            for j in range(len(self.W1)):
                da1 = dz2 * self.W2[0][j]
                dz1 = da1 if z1_row[j] > 0 else 0.0
                db1[j] += dz1
                
                for k in range(len(self.W1[0])):
                    dW1[j][k] += dz1 * X_batch[i][k]
        
        for j in range(len(dW1)):
            db1[j] /= batch_size
            for k in range(len(dW1[0])):
                dW1[j][k] /= batch_size
        
        for j in range(len(self.W2[0])):
            self.W2[0][j] -= eta * (dW2[0][j] + lambda_reg * self.W2[0][j])
        self.b2[0][0] -= eta * db2[0]
        
        for i in range(len(self.W1)):
            self.b1[i][0] -= eta * db1[i]
            for j in range(len(self.W1[0])):
                self.W1[i][j] -= eta * (dW1[i][j] + lambda_reg * self.W1[i][j])
        
        return error_total / batch_size
    
    def predict_manual(self, X_list):
        """Predicciones manuales."""
        predictions = []
        for x in X_list:
            z1_row = [0.0] * len(self.W1)
            a1_row = [0.0] * len(self.W1)
            
            for i, w_row in enumerate(self.W1):
                z1_val = self.b1[i][0]
                for j, w_val in enumerate(w_row):
                    z1_val += w_val * x[j]
                z1_row[i] = z1_val
                a1_row[i] = self.relu(z1_val)
            
            z2_val = self.b2[0][0]
            for j, w_val in enumerate(self.W2[0]):
                z2_val += w_val * a1_row[j]
            
            y_val = self.sigmoid(z2_val)
            predictions.append(1 if y_val > 0.5 else 0)
        
        return predictions
    
    def entrenar(self, X_train, Y_train, X_test, Y_test, n_hidden, eta, min_error, 
                max_epochs, lambda_reg=0.01, callback=None, batch_size=16):
        """Entrena la red neuronal con cálculos manuales."""
        X_train = X_train.astype(np.float32).tolist()
        Y_train = Y_train.astype(np.float32).tolist()
        X_test = X_test.astype(np.float32).tolist()
        Y_test = Y_test.astype(np.float32).tolist()
        
        n_in = len(X_train[0])
        n_out = 1
        self.inicializar_pesos(n_in, n_hidden, n_out)
        
        best_test_acc = 0
        best_W1 = [row[:] for row in self.W1]
        best_b1 = [row[:] for row in self.b1]
        best_W2 = [row[:] for row in self.W2]
        best_b2 = [row[:] for row in self.b2]
        patience = max(50, (max_epochs - 100) // 2)
        patience_counter = 0
        
        error_history = []
        train_acc_history = []
        test_acc_history = []
        
        n_samples = len(X_train)
        n_batches = (n_samples + batch_size - 1) // batch_size
        
        for ep in range(max_epochs):
            indices = list(range(n_samples))
            np.random.shuffle(indices)
            error_total = 0.0
            
            for batch_idx in range(n_batches):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, n_samples)
                batch_indices = indices[start_idx:end_idx]
                
                X_batch = [X_train[i] for i in batch_indices]
                Y_batch = [Y_train[i] for i in batch_indices]
                
                z1, a1, z2, y = self.forward_manual(X_batch)
                error_total += self.backward_manual(X_batch, Y_batch, z1, a1, z2, y, eta, lambda_reg)
            
            mse = error_total / n_batches
            error_history.append(mse)
            
            pred_train = self.predict_manual(X_train)
            acc_train = sum(1 for p, t in zip(pred_train, Y_train) if p == int(t)) / len(Y_train) * 100
            train_acc_history.append(acc_train)
            
            pred_test = self.predict_manual(X_test)
            acc_test = sum(1 for p, t in zip(pred_test, Y_test) if p == int(t)) / len(Y_test) * 100
            test_acc_history.append(acc_test)
            
            if acc_test > best_test_acc:
                best_test_acc = acc_test
                best_W1 = [row[:] for row in self.W1]
                best_b1 = [row[:] for row in self.b1]
                best_W2 = [row[:] for row in self.W2]
                best_b2 = [row[:] for row in self.b2]
                patience_counter = 0
            else:
                patience_counter += 1
            
            if callback:
                callback(ep, max_epochs, mse, acc_train, acc_test, best_test_acc, patience_counter, patience)
            
            if self.training_cancelled:
                return {
                    'cancelled': True,
                    'W1': None, 'b1': None, 'W2': None, 'b2': None,
                    'epochs': ep + 1
                }
            
            if ep + 1 >= 100:
                if mse <= min_error:
                    break
                if ep + 1 >= 150:
                    if patience_counter >= patience:
                        break
        
        self.W1 = best_W1
        self.b1 = best_b1
        self.W2 = best_W2
        self.b2 = best_b2
        
        pred_test = self.predict_manual(X_test)
        tp = sum(1 for p, t in zip(pred_test, Y_test) if p == 1 and t == 1)
        fp = sum(1 for p, t in zip(pred_test, Y_test) if p == 1 and t == 0)
        tn = sum(1 for p, t in zip(pred_test, Y_test) if p == 0 and t == 0)
        fn = sum(1 for p, t in zip(pred_test, Y_test) if p == 0 and t == 1)
        
        accuracy = (tp + tn) / len(Y_test) * 100 if len(Y_test) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'cancelled': False,
            'W1': self.W1,
            'b1': self.b1,
            'W2': self.W2,
            'b2': self.b2,
            'epochs': ep + 1,
            'error_history': error_history,
            'train_acc_history': train_acc_history,
            'test_acc_history': test_acc_history,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn
        }
    
    def guardar_pesos(self, path, n_in, n_hidden):
        """Guarda los pesos en archivo de texto."""
        with open(path, "w") as f:
            f.write(f"{n_in}\n{n_hidden}\n")
            for row in self.W1:
                for val in row:
                    f.write(f"{float(val)}\n")
            for row in self.b1:
                f.write(f"{float(row[0])}\n")
            for row in self.W2:
                for val in row:
                    f.write(f"{float(val)}\n")
            f.write(f"{float(self.b2[0][0])}\n")
    
    @staticmethod
    def cargar_pesos(path):
        """Carga los pesos desde archivo."""
        with open(path, "r") as f:
            n_in = int(f.readline().strip())
            n_hidden = int(f.readline().strip())
            
            W1 = []
            for i in range(n_hidden):
                row = []
                for j in range(n_in):
                    row.append(float(f.readline().strip()))
                W1.append(row)
            
            b1 = []
            for i in range(n_hidden):
                b1.append([float(f.readline().strip())])
            
            W2 = []
            row = []
            for j in range(n_hidden):
                row.append(float(f.readline().strip()))
            W2.append(row)
            
            b2 = [[float(f.readline().strip())]]
        
        return W1, b1, W2, b2
    
    def cargar_dataset_manual(self, path_sanos, path_enfermos, preprocesar_func):
        """
        Carga imágenes desde directorios.
        
        Args:
            path_sanos: Ruta a carpeta con imágenes sanas
            path_enfermos: Ruta a carpeta con imágenes enfermas
            preprocesar_func: Función para preprocesar imágenes
        
        Returns:
            X: Array de características (N, num_features)
            Y: Array de etiquetas (N,)
        """
        from image_processor import ImageProcessor
        
        X, Y = [], []
        for path, label in [(path_sanos, 0), (path_enfermos, 1)]:  
            for file in os.listdir(path):
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    img = ImageProcessor.leer_imagen(os.path.join(path, file), 1)
                    if img is None:
                        continue
                    img = img + np.random.normal(0, 0.01, img.shape)
                    img = np.clip(img, 0, 255).astype(np.uint8)
                    img_res = preprocesar_func(img)
                    if img_res is None:
                        continue
                    X.append(img_res)
                    Y.append(label)
        return np.array(X, dtype=np.float32), np.array(Y, dtype=np.uint8)
    
    @staticmethod
    def split_dataset(X, Y, train_ratio=0.7):
        """Divide el dataset en entrenamiento y prueba."""
        n = len(X)
        indices = np.arange(n)
        np.random.shuffle(indices)
        split = int(n * train_ratio)
        train_idx = indices[:split]
        test_idx = indices[split:]
        return X[train_idx].astype(np.float32), Y[train_idx].astype(np.uint8), X[test_idx].astype(np.float32), Y[test_idx].astype(np.uint8)
    
    def inicializar_pesos(self, n_in, n_hidden, n_out):
        """Inicializa los pesos de la red con Xavier initialization."""
        self.W1 = np.random.randn(n_hidden, n_in).astype(np.float32) * np.sqrt(2.0 / n_in)
        self.b1 = np.full((n_hidden, 1), 0.01, dtype=np.float32)
        self.W2 = np.random.randn(n_out, n_hidden).astype(np.float32) * np.sqrt(2.0 / n_hidden)
        self.b2 = np.zeros((1, 1), dtype=np.float32)
    
    def forward(self, X):
        """Propagación hacia adelante vectorizada."""
        z1 = np.dot(X, self.W1.T) + self.b1.T
        a1 = np.maximum(0, z1)
        z2 = np.dot(a1, self.W2.T) + self.b2
        y = 1.0 / (1.0 + np.exp(-np.clip(z2, -500, 500)))
        return z1, a1, z2, y
    
    def backward_batch(self, X_batch, Y_batch, z1, a1, z2, y, eta, lambda_reg, batch_size):
        """Retropropagación vectorizada para mini-batch."""
        error = y - Y_batch
        dz2 = error * y * (1.0 - y)
        dW2 = np.dot(dz2.T, a1) / batch_size
        db2 = np.mean(dz2, axis=0, keepdims=True)

        da1 = np.dot(dz2, self.W2)
        dz1 = da1 * (z1 > 0)
        dW1 = np.dot(dz1.T, X_batch) / batch_size
        db1 = np.mean(dz1, axis=0, keepdims=True).T

        self.W2 -= eta * (dW2 + lambda_reg * self.W2)
        self.b2 -= eta * db2.T
        self.W1 -= eta * (dW1 + lambda_reg * self.W1)
        self.b1 -= eta * db1
        
        return np.sum(error ** 2) / batch_size
    
    def predict(self, X):
        """Realiza predicciones vectorizadas en un dataset."""
        z1 = np.dot(X, self.W1.T) + self.b1.T
        a1 = np.maximum(0, z1)
        z2 = np.dot(a1, self.W2.T) + self.b2
        y = 1.0 / (1.0 + np.exp(-np.clip(z2, -500, 500)))
        return (y > 0.5).astype(np.uint8)
    
    def entrenar(self, X_train, Y_train, X_test, Y_test, n_hidden, eta, min_error, 
                max_epochs, lambda_reg=0.05, callback=None, batch_size=32):
        """
        Entrena la red neuronal con early stopping y mini-batches.
        
        Args:
            X_train, Y_train: Datos de entrenamiento
            X_test, Y_test: Datos de prueba
            n_hidden: Número de neuronas en capa oculta
            eta: Tasa de aprendizaje
            min_error: Error mínimo de convergencia
            max_epochs: Número máximo de épocas
            lambda_reg: Factor de regularización L2
            callback: Función callback para reportar progreso
            batch_size: Tamaño del mini-batch
        
        Returns:
            Diccionario con resultados del entrenamiento
        """
        X_train = X_train.astype(np.float32)
        Y_train = Y_train.astype(np.float32).reshape(-1, 1)
        X_test = X_test.astype(np.float32)
        Y_test = Y_test.astype(np.float32).reshape(-1, 1)
        
        n_in = X_train.shape[1]
        n_out = 1
        self.inicializar_pesos(n_in, n_hidden, n_out)
        
        # Early Stopping
        best_test_acc = 0
        best_W1 = self.W1.copy()
        best_b1 = self.b1.copy()
        best_W2 = self.W2.copy()
        best_b2 = self.b2.copy()
        patience = max(50, (max_epochs - 100) // 2)
        patience_counter = 0
        
        error_history = []
        train_acc_history = []
        test_acc_history = []
        
        n_samples = len(X_train)
        n_batches = (n_samples + batch_size - 1) // batch_size
        indices = np.arange(n_samples)
        
        for ep in range(max_epochs):
            np.random.shuffle(indices)
            error_total = 0.0
            n_processed = 0
            
            for batch_idx in range(n_batches):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, n_samples)
                batch_indices = indices[start_idx:end_idx]
                
                X_batch = X_train[batch_indices]
                Y_batch = Y_train[batch_indices]
                curr_batch_size = len(X_batch)
                
                z1, a1, z2, y = self.forward(X_batch)
                error_total += self.backward_batch(X_batch, Y_batch, z1, a1, z2, y, eta, lambda_reg, curr_batch_size)
                n_processed += curr_batch_size
            
            reg_loss = 0.5 * lambda_reg * (np.sum(self.W1**2) + np.sum(self.W2**2))
            mse = error_total / n_batches + reg_loss
            error_history.append(mse)
            
            pred_train = self.predict(X_train)
            acc_train = np.mean(pred_train == (Y_train > 0.5).astype(np.uint8)) * 100
            train_acc_history.append(acc_train)
            
            pred_test = self.predict(X_test)
            acc_test = np.mean(pred_test == (Y_test > 0.5).astype(np.uint8)) * 100
            test_acc_history.append(acc_test)
            
            # Early Stopping
            if acc_test > best_test_acc:
                best_test_acc = acc_test
                best_W1 = self.W1.copy()
                best_b1 = self.b1.copy()
                best_W2 = self.W2.copy()
                best_b2 = self.b2.copy()
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Callback para reportar progreso
            if callback:
                callback(ep, max_epochs, mse, acc_train, acc_test, best_test_acc, patience_counter, patience)
            
            # Verificar si el usuario canceló el entrenamiento
            if self.training_cancelled:
                return {
                    'cancelled': True,
                    'W1': None, 'b1': None, 'W2': None, 'b2': None,
                    'epochs': ep + 1
                }
            
            # Criterios de parada
            if ep + 1 >= 100:
                if mse <= min_error:
                    break
                if ep + 1 >= 150:
                    if patience_counter >= patience:
                        break
        
        # Usar los mejores pesos encontrados
        self.W1 = best_W1
        self.b1 = best_b1
        self.W2 = best_W2
        self.b2 = best_b2
        
        # Calcular métricas finales
        pred_test = self.predict(X_test)
        Y_test_binary = (Y_test > 0.5).astype(np.uint8)
        tn = np.sum((pred_test == 0) & (Y_test_binary == 0))
        fp = np.sum((pred_test == 1) & (Y_test_binary == 0))
        fn = np.sum((pred_test == 0) & (Y_test_binary == 1))
        tp = np.sum((pred_test == 1) & (Y_test_binary == 1))
        
        accuracy = np.mean(pred_test == Y_test_binary) * 100
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'cancelled': False,
            'W1': self.W1,
            'b1': self.b1,
            'W2': self.W2,
            'b2': self.b2,
            'epochs': ep + 1,
            'error_history': error_history,
            'train_acc_history': train_acc_history,
            'test_acc_history': test_acc_history,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn
        }
    
    def guardar_pesos(self, path, n_in, n_hidden):
        """Guarda los pesos de la red en un archivo de texto."""
        with open(path, "w") as f:
            f.write(f"{n_in}\n{n_hidden}\n")
            np.savetxt(f, self.W1.astype(np.float32).flatten())
            np.savetxt(f, self.b1.astype(np.float32).flatten())
            np.savetxt(f, self.W2.astype(np.float32).flatten())
            f.write(f"{float(self.b2.item())}\n")
    
    @staticmethod
    def cargar_pesos(path):
        """Carga los pesos de la red desde un archivo."""
        datos = np.loadtxt(path, dtype=np.float32)
        n_in = int(datos[0])
        n_hidden = int(datos[1])
        idx = 2
        W1 = datos[idx:idx + n_in*n_hidden].reshape((n_hidden, n_in)).astype(np.float32)
        idx += n_in*n_hidden
        b1 = datos[idx:idx + n_hidden].reshape((n_hidden, 1)).astype(np.float32)
        idx += n_hidden
        W2 = datos[idx:idx + n_hidden].reshape((1, n_hidden)).astype(np.float32)
        b2 = np.array([[datos[idx + n_hidden]]], dtype=np.float32)
        return W1, b1, W2, b2
