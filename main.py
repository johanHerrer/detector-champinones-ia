"""
Aplicación principal del Sistema de Clasificación de Champiñones.
Interfaz gráfica que integra procesamiento de imágenes, entrenamiento RNA y aplicación.
"""

import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
import os
from typing import Optional, Tuple

from image_processor import ImageProcessor
from neural_network_trainer import NeuralNetworkTrainer
from mushroom_application import MushroomApplication


class AppChampinones:
    """Aplicación principal con interfaz gráfica."""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Sistema RNA: Conteo y Clasificación de Champiñones")
        self.root.geometry("800x600")
        self.root.minsize(600, 450)
        self.root.resizable(True, True)
        
        # Instanciar clases
        self.image_processor = ImageProcessor()
        self.nn_trainer = NeuralNetworkTrainer()
        self.mushroom_app = MushroomApplication()
        
        # Colores modernos
        self.PRIMARY_COLOR = "#2c3e50"
        self.SECONDARY_COLOR = "#3498db"
        self.ACCENT_COLOR = "#e74c3c"
        self.BG_COLOR = "#ecf0f1"
        self.LIGHT_BG = "#ffffff"
        self.TEXT_COLOR = "#2c3e50"
        
        # Variable para controlar cancelación de entrenamiento
        self.training_cancelled = False
        
        # Historial de errores durante el entrenamiento
        self.error_history = []
        
        # Fondo principal
        self.root.configure(bg=self.BG_COLOR)

        # Header mejorado
        header_frame = tk.Frame(self.root, bg=self.PRIMARY_COLOR, height=80)
        header_frame.pack(fill="x", padx=0, pady=0)
        header_frame.pack_propagate(False)
        
        tk.Label(header_frame, text="SISTEMA DE CLASIFICACIÓN", font=("Arial", 20, "bold"), 
                bg=self.PRIMARY_COLOR, fg="white").pack(pady=15)
        tk.Label(header_frame, text="Conteo y Diagnóstico de Champiñones con RNA", 
                font=("Arial", 10), bg=self.PRIMARY_COLOR, fg="#bdc3c7").pack()

        button_frame = tk.Frame(self.root, bg=self.BG_COLOR)
        button_frame.pack(pady=30, padx=20, fill="both", expand=True)

        # Botones mejorados
        btn_config = {
            "font": ("Arial", 12, "bold"),
            "bg": self.SECONDARY_COLOR,
            "fg": "white",
            "activebackground": "#2980b9",
            "activeforeground": "white",
            "bd": 0,
            "padx": 20,
            "pady": 15,
            "relief": "flat",
            "cursor": "hand2"
        }
        
        btn1 = tk.Button(button_frame, text="🔍 Procesamiento Digital", 
                        command=self.open_processing_window, **btn_config)
        btn1.pack(pady=8, fill="x")
        
        btn2 = tk.Button(button_frame, text="🧠 Entrenamiento RNA", 
                        command=self.open_training_window, **btn_config)
        btn2.pack(pady=8, fill="x")
        
        btn3 = tk.Button(button_frame, text="🍄 Aplicación y Conteo Real", 
                        command=self.open_application_window, **btn_config)
        btn3.pack(pady=8, fill="x")

        self.center_window(self.root, 800, 600)

    def center_window(self, window, width, height):
        """Centra la ventana en la pantalla."""
        window.update_idletasks()
        screen_width = window.winfo_screenwidth()
        screen_height = window.winfo_screenheight()
        x = max(0, int((screen_width - width) / 2))
        y = max(0, int((screen_height - height) / 2))
        window.geometry(f"{width}x{height}+{x}+{y}")

    def open_processing_window(self):
        """Abre ventana de procesamiento digital."""
        proc_win = tk.Toplevel(self.root)
        proc_win.title("Procesamiento Digital de Imágenes")
        proc_win.geometry("1200x800")
        proc_win.minsize(1000, 700)
        proc_win.resizable(True, True)
        proc_win.configure(bg=self.BG_COLOR)
        self.center_window(proc_win, 1200, 800)

        header = tk.Frame(proc_win, bg=self.PRIMARY_COLOR, height=60)
        header.pack(fill="x", padx=0, pady=0)
        header.pack_propagate(False)
        tk.Label(header, text="PROCESAMIENTO DIGITAL", font=("Arial", 14, "bold"), 
                bg=self.PRIMARY_COLOR, fg="white").pack(pady=10)

        content = tk.Frame(proc_win, bg=self.BG_COLOR)
        content.pack(fill="both", expand=True, padx=15, pady=15)

        btn_frame = tk.Frame(content, bg=self.BG_COLOR)
        btn_frame.pack(fill="x", pady=(0, 10))
        tk.Button(btn_frame, text="📁 Seleccionar imagen", 
                 command=lambda: self.gui_procesamiento(proc_win, content), 
                 font=("Arial", 10, "bold"), bg=self.SECONDARY_COLOR, fg="white", 
                 activebackground="#2980b9", relief="flat", padx=15, pady=8).pack(side="left")
        
        self.proc_path_label = tk.Label(content, text="No hay imagen seleccionada", wraplength=1100, 
                                       justify="left", bg=self.BG_COLOR, fg=self.TEXT_COLOR, font=("Arial", 9))
        self.proc_path_label.pack(pady=(0, 10), anchor="w")

        self.proc_image_frame = tk.Frame(content, bg=self.BG_COLOR)
        self.proc_image_frame.pack(fill="both", expand=True)
        
        # Grid responsivo
        for i in range(3):
            self.proc_image_frame.grid_columnconfigure(i, weight=1)
        for i in range(2):
            self.proc_image_frame.grid_rowconfigure(i, weight=1)

        self.proc_titles = ["Original", "Grises", "Filtro-Gaussiano", "Detección de Bordes(Sobel)", "Normalización"]
        self.proc_img_labels = []
        self.proc_imgs = []

        for i, title in enumerate(self.proc_titles):
            frame = tk.Frame(self.proc_image_frame, bg=self.LIGHT_BG, bd=2, relief="solid")
            frame.grid(row=(i // 3), column=i % 3, padx=5, pady=5, sticky="nsew")
            tk.Label(frame, text=title, font=("Arial", 10, "bold"), bg=self.LIGHT_BG, fg=self.TEXT_COLOR).pack(pady=(5, 0))
            img_label = tk.Label(frame, bg="#d5dbdb")
            img_label.pack(padx=5, pady=5, fill="both", expand=True)
            self.proc_img_labels.append(img_label)

    def gui_procesamiento(self, win, content):
        """Procesa imagen seleccionada y muestra etapas."""
        file_path = filedialog.askopenfilename(parent=win, filetypes=[("Images", "*.jpg *.png *.jpeg *.bmp")])
        if not file_path:
            return

        img = self.image_processor.leer_imagen(file_path)
        if img is None:
            messagebox.showerror("Error", f"No se pudo abrir la imagen:\n{file_path}", parent=win)
            return

        self.proc_path_label.config(text=file_path)

        img_stages = self.image_processor.procesar_imagen_digital(img)
        if img_stages is None:
            messagebox.showerror("Error", "Error al procesar la imagen", parent=win)
            return

        self.proc_imgs = []
        for label_widget, img_arr in zip(self.proc_img_labels, img_stages):
            img_tk = self.image_processor.cv2_to_tk(img_arr, size=(320, 200))
            self.proc_imgs.append(img_tk)
            label_widget.config(image=img_tk)

    def open_training_window(self):
        """Abre ventana de entrenamiento de red neuronal."""
        train_win = tk.Toplevel(self.root)
        train_win.title("Entrenamiento de Red Neuronal")
        train_win.geometry("1200x900")
        train_win.minsize(1000, 750)
        train_win.resizable(True, True)
        train_win.configure(bg=self.BG_COLOR)
        self.center_window(train_win, 1200, 900)

        header = tk.Frame(train_win, bg=self.PRIMARY_COLOR, height=60)
        header.pack(fill="x", padx=0, pady=0)
        header.pack_propagate(False)
        tk.Label(header, text="ENTRENAMIENTO RNA", font=("Arial", 14, "bold"), 
                bg=self.PRIMARY_COLOR, fg="white").pack(pady=10)

        content = tk.Frame(train_win, bg=self.BG_COLOR)
        content.pack(fill="both", expand=True, padx=15, pady=15)

        # Panel de procesamiento de dataset
        dataset_panel = tk.Frame(content, bg=self.LIGHT_BG, bd=1, relief="solid")
        dataset_panel.pack(fill="x", pady=(0, 15))
        
        tk.Label(dataset_panel, text="PROCESAMIENTO DE DATASET", font=("Arial", 10, "bold"), 
                bg=self.LIGHT_BG, fg=self.PRIMARY_COLOR).pack(anchor="w", padx=10, pady=(10, 5))
        
        dataset_btn_frame = tk.Frame(dataset_panel, bg=self.LIGHT_BG)
        dataset_btn_frame.pack(fill="x", padx=10, pady=(5, 10))
        
        self.process_dataset_button = tk.Button(dataset_btn_frame, text="📊 Procesar y Guardar Dataset", 
                                                command=self.procesar_dataset, 
                                                font=("Arial", 10, "bold"), bg="#16a085", fg="white", 
                                                activebackground="#138d75", relief="flat", padx=15, pady=8)
        self.process_dataset_button.pack(side="left", padx=(0, 10))
        
        self.dataset_status_label = tk.Label(dataset_btn_frame, text="Dataset no procesado", 
                                            font=("Arial", 9), bg=self.LIGHT_BG, fg="#7f8c8d")
        self.dataset_status_label.pack(side="left")

        # Panel de controles
        controls = tk.Frame(content, bg=self.LIGHT_BG, bd=1, relief="solid")
        controls.pack(fill="x", pady=(0, 15))
        
        tk.Label(controls, text="PARÁMETROS DE ENTRENAMIENTO", font=("Arial", 10, "bold"), 
                bg=self.LIGHT_BG, fg=self.PRIMARY_COLOR).pack(anchor="w", padx=10, pady=(10, 5))

        params_grid = tk.Frame(controls, bg=self.LIGHT_BG)
        params_grid.pack(fill="x", padx=10, pady=(5, 10))
        params_grid.grid_columnconfigure(0, weight=0)
        params_grid.grid_columnconfigure(1, weight=1)
        params_grid.grid_columnconfigure(2, weight=0)
        params_grid.grid_columnconfigure(3, weight=1)

        tk.Label(params_grid, text="Tasa de aprendizaje:", font=("Arial", 9), 
                bg=self.LIGHT_BG, fg=self.TEXT_COLOR).grid(row=0, column=0, sticky="w", padx=5, pady=3)
        self.ent_eta = tk.Entry(params_grid, width=8, font=("Arial", 9))
        self.ent_eta.insert(0, "0.05")
        self.ent_eta.grid(row=0, column=1, padx=5, pady=3)

        tk.Label(params_grid, text="Error mínimo:", font=("Arial", 9), 
                bg=self.LIGHT_BG, fg=self.TEXT_COLOR).grid(row=0, column=2, sticky="w", padx=5, pady=3)
        self.ent_min_error = tk.Entry(params_grid, width=8, font=("Arial", 9))
        self.ent_min_error.insert(0, "0.01")
        self.ent_min_error.grid(row=0, column=3, padx=5, pady=3)

        tk.Label(params_grid, text="Límite de épocas:", font=("Arial", 9), 
                bg=self.LIGHT_BG, fg=self.TEXT_COLOR).grid(row=1, column=0, sticky="w", padx=5, pady=3)
        self.ent_epochs = tk.Entry(params_grid, width=8, font=("Arial", 9))
        self.ent_epochs.insert(0, "300")
        self.ent_epochs.grid(row=1, column=1, padx=5, pady=3)

        tk.Label(params_grid, text="Neurona capa oculta:", font=("Arial", 9), 
                bg=self.LIGHT_BG, fg=self.TEXT_COLOR).grid(row=1, column=2, sticky="w", padx=5, pady=3)
        self.ent_hidden = tk.Entry(params_grid, width=8, font=("Arial", 9))
        self.ent_hidden.insert(0, "30")
        self.ent_hidden.grid(row=1, column=3, padx=5, pady=3)

        button_frame = tk.Frame(controls, bg=self.LIGHT_BG)
        button_frame.pack(fill="x", padx=10, pady=(0, 10))

        self.train_button = tk.Button(button_frame, text="▶ Iniciar entrenamiento", 
                                     command=self.iniciar_entrenamiento, 
                                     font=("Arial", 11, "bold"), bg=self.ACCENT_COLOR, fg="white", 
                                     activebackground="#c0392b", relief="flat", padx=20, pady=10)
        self.train_button.pack(side="left", padx=(0, 10))

        self.cancel_button = tk.Button(button_frame, text="\u26a0 Cancelar", 
                                       command=self.cancelar_entrenamiento, 
                                       font=("Arial", 11, "bold"), bg="#95a5a6", fg="white", 
                                       activebackground="#7f8c8d", relief="flat", padx=20, pady=10, 
                                       state="disabled")
        self.cancel_button.pack(side="left")

        main_content = tk.Frame(content, bg=self.BG_COLOR)
        main_content.pack(fill="both", expand=True)
        main_content.grid_columnconfigure(0, weight=2)
        main_content.grid_columnconfigure(1, weight=1)
        main_content.grid_rowconfigure(0, weight=1)

        left_frame = tk.Frame(main_content, bg=self.LIGHT_BG, bd=1, relief="solid")
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 7), pady=(0, 0))
        left_frame.grid_rowconfigure(0, weight=0)
        left_frame.grid_rowconfigure(1, weight=2)
        left_frame.grid_columnconfigure(0, weight=1)

        tk.Label(left_frame, text="MSE vs Épocas", font=("Arial", 11, "bold"), 
                bg=self.LIGHT_BG, fg=self.PRIMARY_COLOR).grid(row=0, column=0, sticky="w", padx=10, pady=(10, 5))
        self.train_canvas = tk.Canvas(left_frame, bg="white", bd=1, relief="solid")
        self.train_canvas.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))
        self._draw_canvas_axes()

        log_frame = tk.Frame(left_frame, bg=self.LIGHT_BG, bd=1, relief="solid")
        log_frame.grid(row=2, column=0, sticky="nsew", padx=10, pady=(0, 10))
        log_frame.grid_rowconfigure(1, weight=1)
        log_frame.grid_columnconfigure(0, weight=1)

        tk.Label(log_frame, text="Registro de entrenamiento", font=("Arial", 10, "bold"), 
                 bg=self.LIGHT_BG, fg=self.PRIMARY_COLOR).grid(row=0, column=0, sticky="w", padx=10, pady=(8, 2))
        log_scroll = tk.Scrollbar(log_frame)
        log_scroll.grid(row=1, column=1, sticky="ns", padx=(0, 10), pady=10)
        self.train_log = tk.Text(log_frame, height=5, bg="white", fg=self.TEXT_COLOR, 
                                 font=("Arial", 9), yscrollcommand=log_scroll.set, wrap="none")
        self.train_log.grid(row=1, column=0, sticky="nsew", padx=(10, 0), pady=10)
        log_scroll.config(command=self.train_log.yview)

        right_frame = tk.Frame(main_content, bg=self.LIGHT_BG, bd=1, relief="solid")
        right_frame.grid(row=0, column=1, sticky="nsew", padx=(7, 0), pady=(0, 0))
        right_frame.grid_rowconfigure(1, weight=1)
        right_frame.grid_columnconfigure(0, weight=1)

        tk.Label(right_frame, text="Métricas y Generalización", font=("Arial", 11, "bold"), 
                bg=self.LIGHT_BG, fg=self.PRIMARY_COLOR).pack(padx=10, pady=10)
        scroll = tk.Canvas(right_frame, bg="white", bd=1, relief="solid")
        scroll.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        self.metrics_frame = tk.Frame(scroll, bg="white")
        scroll.create_window(0, 0, window=self.metrics_frame, anchor="nw")
        self.metrics_frame.bind("<Configure>", lambda e: scroll.configure(scrollregion=scroll.bbox("all")))
        
        self.train_info_label = tk.Label(content, text="Procese el dataset primero", anchor="w", justify="left", 
                                        wraplength=1180, bg=self.LIGHT_BG, fg=self.TEXT_COLOR, font=("Arial", 9))
        self.train_info_label.pack(fill="x", pady=(10, 0))

    def cancelar_entrenamiento(self):
        """Cancela el entrenamiento en curso."""
        self.training_cancelled = True
        self.nn_trainer.training_cancelled = True
        self.train_info_label.config(text="Cancelando entrenamiento...")
        self._append_train_log("Solicitud de cancelación recibida.")

    def procesar_dataset(self):
        """Procesa todo el dataset y lo guarda para entrenamientos posteriores."""
        try:
            path_sanos, path_enfermos, dataset_cache = self._obtener_rutas_dataset()

            if not os.path.isdir(path_sanos) or not os.path.isdir(path_enfermos):
                messagebox.showerror("Error", "No se encontraron las carpetas de dataset.")
                return

            self.process_dataset_button.config(state="disabled")
            self.dataset_status_label.config(text="Procesando dataset...", fg="#f39c12")
            self.root.update_idletasks()

            X, Y = self.image_processor.procesar_dataset_completo(
                path_sanos, path_enfermos, dataset_cache
            )
            
            if len(X) < 100:
                messagebox.showerror("Error", "Necesita al menos 100 imágenes en total.")
                self.dataset_status_label.config(text="Error: Imágenes insuficientes", fg="#e74c3c")
                self.process_dataset_button.config(state="normal")
                return
            
            sanas = np.sum(Y == 0)
            enfermas = np.sum(Y == 1)
            
            self.dataset_status_label.config(
                text=f"✓ Dataset procesado: {len(X)} imágenes ({sanas} sanas, {enfermas} enfermas)",
                fg="#27ae60"
            )
            messagebox.showinfo("Éxito", f"Dataset procesado correctamente:\n- {len(X)} imágenes totales\n- {sanas} sanas\n- {enfermas} enfermas")
            self.process_dataset_button.config(state="normal")
            
        except KeyboardInterrupt:
            self.dataset_status_label.config(text="Procesamiento cancelado", fg="#e74c3c")
            self.process_dataset_button.config(state="normal")
            return
        except Exception as e:
            messagebox.showerror("Error", f"Error al procesar dataset:\n{str(e)}")
            self.dataset_status_label.config(text="Error en procesamiento", fg="#e74c3c")
            self.process_dataset_button.config(state="normal")

    def reiniciar_botones_entrenamiento(self):
        """Reinicia los botones de entrenamiento."""
        self.training_cancelled = False
        self.nn_trainer.training_cancelled = False
        self.train_button.config(state="normal")
        self.cancel_button.config(state="disabled")

    def _append_train_log(self, message):
        """Añade un mensaje al log de entrenamiento."""
        if not hasattr(self, "train_log"):
            return
        self.train_log.config(state="normal")
        self.train_log.insert("end", message + "\n")
        self.train_log.see("end")
        self.train_log.config(state="disabled")


    def iniciar_entrenamiento(self):
        """Inicia el entrenamiento de la red neuronal usando dataset preprocesado."""
        try:
            try:
                eta = float(self.ent_eta.get())
                min_error = float(self.ent_min_error.get())
                epochs = int(self.ent_epochs.get())
                n_hidden = int(self.ent_hidden.get())
            except ValueError:
                messagebox.showerror("Error", "Ingrese valores numéricos válidos para los parámetros.")
                return

            lambda_reg = 0.05
            epochs = max(100, min(epochs, 1000))
            self.ent_epochs.delete(0, tk.END)
            self.ent_epochs.insert(0, str(epochs))

            _, _, dataset_cache = self._obtener_rutas_dataset()

            # Cargar dataset preprocesado
            X, Y = self.image_processor.cargar_dataset_procesado(dataset_cache)
            if X is None or Y is None:
                messagebox.showerror("Error", "Dataset no procesado. Procese el dataset primero.")
                return

            if len(X) < 100:
                messagebox.showerror("Error", "Necesita al menos 100 imágenes en total.")
                return

            X_train, Y_train, X_test, Y_test = self.nn_trainer.split_dataset(X, Y, train_ratio=0.7)
            self.train_info_label.config(text=f"Entrenando con {len(X_train)} imágenes y probando con {len(X_test)} imágenes...")
            self.train_button.config(state="disabled")
            self.cancel_button.config(state="normal")
            self.training_cancelled = False
            self.nn_trainer.training_cancelled = False
            self.train_log.config(state="normal")
            self.train_log.delete("1.0", "end")
            self.train_log.config(state="disabled")
            self.error_history = []
            self._append_train_log(f"Entrenamiento iniciado: {len(X_train)} patrones de entrenamiento, {len(X_test)} de prueba")

            # Callback para actualizar progreso
            def progreso_callback(ep, max_ep, mse, acc_train, acc_test, best_test, patience_counter, patience):
                self.error_history.append(mse)
                self.train_info_label.config(
                    text=f"Época {ep+1}/{max_ep} - MSE: {mse:.6f} - Train: {acc_train:.2f}% - Test: {acc_test:.2f}%"
                )
                self._append_train_log(f"Ep {ep+1}/{max_ep} | MSE={mse:.6f} | Train={acc_train:.2f}% | Test={acc_test:.2f}% | Mejor test={best_test:.2f}% | Paciencia={patience_counter}/{patience}")
                self._update_error_plot(self.error_history)
                self.root.update_idletasks()

            # Entrenar
            resultado = self.nn_trainer.entrenar(
                X_train, Y_train, X_test, Y_test, n_hidden, eta, min_error, epochs, lambda_reg, progreso_callback
            )

            if resultado['cancelled']:
                self.train_info_label.config(text="Entrenamiento cancelado por el usuario.")
                self.reiniciar_botones_entrenamiento()
                return

            # Mostrar resultados finales
            tp, fp, tn, fn = resultado['tp'], resultado['fp'], resultado['tn'], resultado['fn']
            accuracy, precision, recall, f1 = resultado['accuracy'], resultado['precision'], resultado['recall'], resultado['f1']

            # Guardar pesos
            base_dir = os.path.dirname(os.path.abspath(__file__))
            pesos_path = os.path.join(base_dir, "pesos_red.txt")
            self.nn_trainer.W1 = resultado['W1']
            self.nn_trainer.b1 = resultado['b1']
            self.nn_trainer.W2 = resultado['W2']
            self.nn_trainer.b2 = resultado['b2']
            self.nn_trainer.guardar_pesos(pesos_path, X.shape[1], n_hidden)

            self.reiniciar_botones_entrenamiento()
            
            # Limpiar y mostrar métricas
            for widget in self.metrics_frame.winfo_children():
                widget.destroy()
            
            self._mostrar_metricas_entrenamiento(tp, fp, tn, fn, accuracy, precision, recall, f1, resultado)
            
            self.train_info_label.config(text=f"Entrenamiento finalizado. Epochs: {resultado['epochs']} | Accuracy Test: {accuracy:.2f}%")
            self._append_train_log(f"Entrenamiento finalizado. Epochs: {resultado['epochs']} | Accuracy Test: {accuracy:.2f}%")
        
        except KeyboardInterrupt:
            self.train_info_label.config(text="Entrenamiento cancelado por el usuario (Ctrl+C)")
            self._append_train_log("Entrenamiento interrumpido por el usuario")
            self.reiniciar_botones_entrenamiento()
            return
        except Exception as e:
            messagebox.showerror("Error", f"Error durante el entrenamiento:\n{str(e)}")
            self.train_info_label.config(text="Error durante el entrenamiento")
            self.reiniciar_botones_entrenamiento()
            return
    
    def _mostrar_metricas_entrenamiento(self, tp, fp, tn, fn, accuracy, precision, recall, f1, resultado):
        """Muestra métricas de entrenamiento en el panel de métricas."""
        tk.Label(self.metrics_frame, text="MATRIZ DE CONFUSIÓN", font=("Arial", 10, "bold"), 
                bg="white", fg=self.PRIMARY_COLOR).pack(anchor="w", padx=5, pady=(5, 3))
        tk.Label(self.metrics_frame, text=f"✓ VP: {tp}  ✗ FP: {fp}", font=("Arial", 9), 
                bg="white", fg="#27ae60").pack(anchor="w", padx=10)
        tk.Label(self.metrics_frame, text=f"✗ FN: {fn}  ✓ VN: {tn}", font=("Arial", 9), 
                bg="white", fg="#e74c3c").pack(anchor="w", padx=10)
        
        tk.Label(self.metrics_frame, text="", bg="white").pack()
        tk.Label(self.metrics_frame, text="MÉTRICAS DE RENDIMIENTO", font=("Arial", 10, "bold"), 
                bg="white", fg=self.PRIMARY_COLOR).pack(anchor="w", padx=5, pady=(5, 3))
        tk.Label(self.metrics_frame, text=f"📊 Precisión: {precision:.4f} ({precision*100:.2f}%)", 
                font=("Arial", 9), bg="white", fg="#3498db").pack(anchor="w", padx=10)
        tk.Label(self.metrics_frame, text=f"🎯 Recall: {recall:.4f} ({recall*100:.2f}%)", 
                font=("Arial", 9), bg="white", fg="#3498db").pack(anchor="w", padx=10)
        tk.Label(self.metrics_frame, text=f"⚖️ F1-Score: {f1:.4f}", 
                font=("Arial", 9), bg="white", fg="#3498db").pack(anchor="w", padx=10)
        tk.Label(self.metrics_frame, text=f"🏆 Accuracy: {accuracy:.2f}%", 
                font=("Arial", 9, "bold"), bg="white", fg=self.ACCENT_COLOR).pack(anchor="w", padx=10)
        
        tk.Label(self.metrics_frame, text="", bg="white").pack()
        tk.Label(self.metrics_frame, text="GENERALIZACIÓN", font=("Arial", 10, "bold"), 
                bg="white", fg=self.PRIMARY_COLOR).pack(anchor="w", padx=5, pady=(5, 3))
        train_acc_final = resultado['train_acc_history'][-1] if resultado['train_acc_history'] else 0
        test_acc_final = resultado['test_acc_history'][-1] if resultado['test_acc_history'] else 0
        tk.Label(self.metrics_frame, text=f"📈 Accuracy Entrenamiento: {train_acc_final:.2f}%", 
                font=("Arial", 9), bg="white", fg="#9b59b6").pack(anchor="w", padx=10)
        tk.Label(self.metrics_frame, text=f"📊 Accuracy Test: {test_acc_final:.2f}%", 
                font=("Arial", 9), bg="white", fg="#2980b9").pack(anchor="w", padx=10)

    def _draw_canvas_axes(self):
        """Dibuja los ejes del gráfico de entrenamiento."""
        self.train_canvas.delete("all")
        left, top, right, bottom = 60, 40, 520, 260
        self.train_canvas.create_line(left, top, left, bottom, fill="black", width=2)
        self.train_canvas.create_line(left, bottom, right, bottom, fill="black", width=2)
        self.train_canvas.create_text((left + right) / 2, bottom + 20, text="Épocas", font=("Arial", 10))
        self.train_canvas.create_text(left - 40, (top + bottom) / 2, text="MSE", font=("Arial", 10), angle=90)
        for i in range(6):
            y = bottom - (bottom - top) * i / 5
            self.train_canvas.create_line(left - 5, y, left, y, fill="black")

    def _update_error_plot(self, error_history):
        """Actualiza el gráfico de error durante el entrenamiento."""
        self._draw_canvas_axes()
        left, top, right, bottom = 60, 40, 520, 260
        epochs = len(error_history)
        if epochs == 0:
            return
        max_error = max(error_history)
        min_error = min(error_history)
        range_error = max_error - min_error if max_error != min_error else max_error if max_error > 0 else 1
        self.train_canvas.create_text(right - 80, top + 15, text=f"Épocas: {epochs}", font=("Arial", 10, "bold"), fill="#2c3e50")
        self.train_canvas.create_text(right - 80, top + 32, text=f"Último MSE: {error_history[-1]:.4f}", font=("Arial", 9), fill="#34495e")
        for i in range(epochs):
            x = left + (right - left) * i / (epochs - 1 if epochs > 1 else 1)
            y = bottom - (bottom - top) * (error_history[i] - min_error) / range_error
            if i > 0:
                x_prev = left + (right - left) * (i - 1) / (epochs - 1 if epochs > 1 else 1)
                y_prev = bottom - (bottom - top) * (error_history[i - 1] - min_error) / range_error
                self.train_canvas.create_line(x_prev, y_prev, x, y, fill="blue", width=2)
            self.train_canvas.create_oval(x - 2, y - 2, x + 2, y + 2, fill="red")

    def open_application_window(self):
        """Abre ventana de detección, conteo y clasificación."""
        app_win = tk.Toplevel(self.root)
        app_win.title("Detección y Clasificación de Champiñones")
        app_win.geometry("1200x700")
        app_win.minsize(1000, 650)
        app_win.resizable(True, True)
        app_win.configure(bg=self.BG_COLOR)
        self.center_window(app_win, 1200, 700)

        header = tk.Frame(app_win, bg=self.PRIMARY_COLOR, height=60)
        header.pack(fill="x", padx=0, pady=0)
        header.pack_propagate(False)
        tk.Label(header, text="DETECCIÓN Y CLASIFICACIÓN DE CHAMPIÑONES", font=("Arial", 14, "bold"), 
                bg=self.PRIMARY_COLOR, fg="white").pack(pady=10)

        content = tk.Frame(app_win, bg=self.BG_COLOR)
        content.pack(fill="both", expand=True, padx=15, pady=15)

        btn_frame = tk.Frame(content, bg=self.BG_COLOR)
        btn_frame.pack(fill="x", pady=(0, 10))
        tk.Button(btn_frame, text="📁 Seleccionar imagen", 
                 command=lambda: self.gui_aplicacion(app_win, content), 
                 font=("Arial", 10, "bold"), bg=self.SECONDARY_COLOR, fg="white", 
                 activebackground="#2980b9", relief="flat", padx=15, pady=8).pack(side="left")
        
        self.app_status_label = tk.Label(content, text="No hay imagen procesada", wraplength=1180, 
                                        justify="left", bg=self.BG_COLOR, fg=self.TEXT_COLOR, font=("Arial", 9))
        self.app_status_label.pack(pady=(0, 10), anchor="w")
        
        self.app_image_label = tk.Label(content, bd=2, relief="solid", bg="#d5dbdb")
        self.app_image_label.pack(padx=5, pady=5, fill="both", expand=True)

    def gui_aplicacion(self, win, content):
        """Detecta, cuenta y clasifica champiñones en una imagen."""
        try:
            W1, b1, W2, b2 = self._cargar_pesos_red()
            file_path = filedialog.askopenfilename(parent=win, filetypes=[("Images", "*.jpg *.png *.jpeg *.bmp")])
            if not file_path:
                return

            img = self._procesar_imagen(file_path)
            self.app_status_label.config(text="Procesando imagen...")
            self.root.update_idletasks()

            # Detectar y contar
            sobel, segmentada = self.mushroom_app.preprocess_for_mushroom_detection(img)
            detections = self.mushroom_app.detect_mushrooms_from_preprocessing(sobel, segmentada)
            
            # Clasificar cada champiñón
            resultado_img = img.copy()
            objetos_clasificados = []
            
            for x, y, w, h in detections:
                patch = img[y:y+h, x:x+w]
                resultado = self.mushroom_app._classify_region(patch, W1, b1, W2, b2, self.image_processor.preprocesar_imagen)
                if resultado is not None:
                    label, color, score = resultado
                    objetos_clasificados.append((x, y, w, h, label, color, score))
            
            # Anotar resultado
            for idx, (x, y, w, h, label, color, score) in enumerate(objetos_clasificados, 1):
                confidence = (1 - score) * 100 if label == "Sano" else score * 100
                cv2.rectangle(resultado_img, (x, y), (x+w, y+h), color, 2)
                label_str = f"{idx}: {label} ({confidence:.0f}%)"
                (text_w, text_h), baseline = cv2.getTextSize(label_str, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                label_y = max(y - 8, text_h + 8)
                cv2.rectangle(resultado_img, (x, label_y - text_h - 8), (x + text_w + 8, label_y + 2), color, -1)
                cv2.putText(resultado_img, label_str, (x + 4, label_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            
            # Estadísticas
            sanos = sum(1 for _, _, _, _, label, _, _ in objetos_clasificados if label == "Sano")
            enfermos = sum(1 for _, _, _, _, label, _, _ in objetos_clasificados if label == "Enfermo")
            
            confianza_sanos = [(1 - s) * 100 for _, _, _, _, label, _, s in objetos_clasificados if label == "Sano"]
            confianza_enfermos = [s * 100 for _, _, _, _, label, _, s in objetos_clasificados if label == "Enfermo"]
            
            conf_sanos_prom = np.mean(confianza_sanos) if confianza_sanos else 0
            conf_enfermos_prom = np.mean(confianza_enfermos) if confianza_enfermos else 0
            
            self.app_status_label.config(
                text=f"Imagen: {resultado_img.shape[1]}x{resultado_img.shape[0]} | Total: {len(objetos_clasificados)} | Sanos: {sanos} ({conf_sanos_prom:.1f}%) | Enfermos: {enfermos} ({conf_enfermos_prom:.1f}%)"
            )
            
            result_img = self.image_processor.cv2_to_tk(resultado_img)
            self.app_image = result_img
            self.app_image_label.config(image=result_img)
            self.root.update_idletasks()
        
        except KeyboardInterrupt:
            self.app_status_label.config(text="Operación cancelada")
            return
        except Exception as e:
            messagebox.showerror("Error", f"Error: {str(e)}")
            return

    # ==================== MÉTODOS AUXILIARES PARA PROCESAMIENTO ====================
    
    def _cargar_pesos_red(self):
        """Carga los pesos de la red neuronal entrenada."""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        pesos_path = os.path.join(base_dir, "pesos_red.txt")
        
        if not os.path.exists(pesos_path):
            raise FileNotFoundError("Los pesos de la red no existen. Entrene la red primero.")
        
        W1, b1, W2, b2 = NeuralNetworkTrainer.cargar_pesos(pesos_path)
        return W1, b1, W2, b2
    
    def _procesar_imagen(self, file_path: str) -> Optional[np.ndarray]:
        """Lee una imagen desde archivo."""
        img = self.image_processor.leer_imagen(file_path)
        if img is None:
            raise FileNotFoundError(f"No se pudo abrir la imagen: {file_path}")
        return img
    
    def _obtener_ruta_dataset_cache(self) -> str:
        """Obtiene la ruta del cache del dataset."""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(base_dir, "dataset_cache.pkl")
    
    def _obtener_rutas_dataset(self) -> Tuple[str, str, str]:
        """Obtiene las rutas de dataset."""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        path_sanos = os.path.join(base_dir, "dataset", "entrenamiento", "sanos")
        path_enfermos = os.path.join(base_dir, "dataset", "entrenamiento", "enfermos")
        dataset_cache = self._obtener_ruta_dataset_cache()
        return path_sanos, path_enfermos, dataset_cache


def main():
    """Función principal."""
    root = tk.Tk()
    app = AppChampinones(root)
    root.mainloop()


if __name__ == "__main__":
    main()
