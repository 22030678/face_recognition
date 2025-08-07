# import face_recognition
# import os
# import pickle

# dataset_dir = "datasetLore"
# encodings_list = []
# full_name_list = []
# student_id_list = []

# for person_dir in os.listdir(dataset_dir):
#     person_path = os.path.join(dataset_dir, person_dir)
#     if not os.path.isdir(person_path):
#         continue

#     full_name, student_id = person_dir.split("_", 1)

#     for image_name in os.listdir(person_path):
#         image_path = os.path.join(person_path, image_name)
#         image = face_recognition.load_image_file(image_path)
#         encodings = face_recognition.face_encodings(image)

#         if len(encodings) > 0:
#             encodings_list.append(encodings[0])
#             full_name_list.append(full_name)
#             student_id_list.append(student_id)

# data = {
#     "full_name": full_name_list,
#     "student_id": student_id_list,
#     "encodings": encodings_list
# }

# with open("encodings.pkl", "wb") as f:
#     pickle.dump(data, f)

# print(f"Se guardaron {len(encodings_list)} rostros.")
# print(list(zip(full_name_list, student_id_list)))



import face_recognition
import os
import pickle

# === CONFIGURA TUS DATOS ===
carpeta_imagenes = "datasetLore"  # Cambia si tu carpeta tiene otro nombre
nombre_completo = "Lorena Lizeth Ortiz Quezada"
matricula = "UTM22030678"  # Tu matrícula o ID

# === ESTRUCTURA PARA GUARDAR DATOS ===
datos_estudiante = {
    "full_name": nombre_completo,
    "student_id": matricula,
    "encodings": []
}

# === PROCESAR CADA IMAGEN ===
for nombre_archivo in os.listdir(carpeta_imagenes):
    ruta_imagen = os.path.join(carpeta_imagenes, nombre_archivo)

    # Cargar la imagen
    imagen = face_recognition.load_image_file(ruta_imagen)

    # Obtener los embeddings (solo el primer rostro encontrado por imagen)
    caras_codificadas = face_recognition.face_encodings(imagen)

    if len(caras_codificadas) > 0:
        datos_estudiante["encodings"].append(caras_codificadas[0])
        print(f"[OK] Embedding generado para {nombre_archivo}")
    else:
        print(f"[ADVERTENCIA] No se detectó rostro en {nombre_archivo}")

# === GUARDAR EN ARCHIVO PKL ===
with open("encodings.pkl", "wb") as archivo_salida:
    pickle.dump(datos_estudiante, archivo_salida)

print("✅ ¡Embeddings guardados correctamente en 'encodings.pkl'!")