import os
import shutil
from PIL import Image

# Carpeta donde están las imágenes originales
input_folder = "imagenes_entrada"

# Carpeta donde se guardarán las imágenes separadas
output_folder = "imagenes_salida"

# Crear carpeta de salida si no existe
os.makedirs(output_folder, exist_ok=True)

# Verificar espacio en disco
stat = shutil.disk_usage(output_folder)
free_space_gb = stat.free / (1024**3)
print(f"Espacio disponible: {free_space_gb:.2f} GB")

# Extensiones válidas
valid_extensions = (".jpg", ".jpeg", ".png", ".webp")

# Recorrer todas las imágenes
for filename in os.listdir(input_folder):

    if filename.lower().endswith(valid_extensions):

        try:
            image_path = os.path.join(input_folder, filename)

            # Abrir imagen
            img = Image.open(image_path)

            width, height = img.size
            print(f"Procesando: {filename} ({width}x{height})")

            # Calcular mitad
            half_width = width // 2
            half_height = height // 2

            # Coordenadas de las 4 divisiones
            crops = [
                (0, 0, half_width, half_height),                     # Arriba izquierda
                (half_width, 0, width, half_height),                # Arriba derecha
                (0, half_height, half_width, height),               # Abajo izquierda
                (half_width, half_height, width, height)            # Abajo derecha
            ]

            # Nombre base sin extensión
            base_name = os.path.splitext(filename)[0]

            # Guardar cada imagen
            for i, crop in enumerate(crops, start=1):

                try:
                    cropped_img = img.crop(crop)

                    output_path = os.path.join(
                        output_folder,
                        f"{base_name}_img_{i}.png"
                    )

                    cropped_img.save(output_path)
                    print(f"  - Guardada: {os.path.basename(output_path)}")
                    
                except KeyboardInterrupt:
                    print("\n⚠️  Proceso interrumpido por el usuario")
                    raise
                except MemoryError:
                    print(f"  ❌ Error de memoria al procesar {filename}")
                    raise
                except IOError as e:
                    print(f"  ❌ Error de E/S: {e}")
                    raise
                except Exception as e:
                    print(f"  ❌ Error al guardar imagen: {e}")
                    raise

            print(f"✅ Procesada: {filename}")

        except KeyboardInterrupt:
            print("\n⚠️  Proceso interrumpido por el usuario")
            break
        except IOError as e:
            print(f"❌ Error al abrir {filename}: {e}")
        except Exception as e:
            print(f"❌ Error inesperado con {filename}: {e}")

print("\n✅ Todas las imágenes fueron procesadas.")