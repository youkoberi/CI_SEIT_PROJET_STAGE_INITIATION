# CI_SEIT_PROJET_STAGE_INITIATION
la reconnaissance facial pour la detection de prsence 
import cv2
import face_recognition
import os
import pandas as pd
from datetime import datetime

# 1. Charger les visages connus

known_faces_dir = r"C:\Users\EZZAHRA\Desktop\stage_iniation_projet\attandance_system\known_faces"

if not os.path.exists(known_faces_dir):
    print(f"[ERREUR] Le dossier {known_faces_dir} n'existe pas. Crée-le et ajoute des images !")
    os.makedirs(known_faces_dir)

known_encodings = []
known_names = []

for filename in os.listdir(known_faces_dir):
    if filename.lower().endswith((".jpg", ".png", ".jpeg")):
        # Extraire le nom depuis le fichier
        name = os.path.splitext(filename)[0]  # ex: "Ali_Ahmed"
        image_path = os.path.join(known_faces_dir, filename)

        # Charger l'image et encoder
        image = face_recognition.load_image_file(image_path)
        encoding = face_recognition.face_encodings(image)

        if encoding:
            known_encodings.append(encoding[0])
            known_names.append(name)

# 2. Initialiser fichier Excel

excel_file = os.path.join(os.path.dirname(known_faces_dir), "presence.xlsx")

if not os.path.exists(excel_file):
    df = pd.DataFrame(columns=["Nom", "Prénom", "Heure"])
    df.to_excel(excel_file, index=False)
    
# 3. Fonction pour enregistrer présence

def enregistrer_presence(nom_prenom):
    try:
        nom, prenom = nom_prenom.split("_", 1)
    except ValueError:
        nom, prenom = nom_prenom, ""

    heure = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_data = pd.DataFrame([[nom, prenom, heure]], columns=["Nom", "Prénom", "Heure"])
    df = pd.read_excel(excel_file)
    df = pd.concat([df, new_data], ignore_index=True)
    df.to_excel(excel_file, index=False)
    print(f"[INFO] Présence enregistrée : {nom} {prenom} à {heure}")

# 4. Acquisition vidéo et reconnaissance

video = cv2.VideoCapture(0)

print("[INFO] Démarrage reconnaissance faciale... (Appuyez sur 'q' pour quitter)")

while True:
    ret, frame = video.read()
    if not ret:
        break

    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    for face_encoding in face_encodings:
        matches = face_recognition.compare_faces(known_encodings, face_encoding)
        name = "Inconnu"

        if True in matches:
            first_match_index = matches.index(True)
            name = known_names[first_match_index]
            enregistrer_presence(name)

        y1, x2, y2, x1 = [v * 4 for v in face_locations[0]] 
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('Reconnaissance Faciale', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()

