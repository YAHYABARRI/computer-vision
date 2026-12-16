
import cv2
from pathlib import Path
from ultralytics import YOLO

# 1. Charger la première frame
image = cv2.imread("premiere_frame.jpg")

if image is None:
    raise FileNotFoundError("Image introuvable")

# 2. Charger le modèle pré-entraîné
model = YOLO("yolo26n.pt")

# 3. Détecter uniquement les véhicules
results = model(
    image,
    classes=[2, 3, 5, 7],
    conf=0.25
)

# 4. Récupérer les résultats
boxes = results[0].boxes

print("Nombre de véhicules détectés :", len(boxes))

# 5. Dessiner les Bounding Boxes
image_annotee = results[0].plot()

# 6. Afficher et enregistrer
Path("outputs").mkdir(exist_ok=True)

cv2.imwrite("outputs/detection.jpg", image_annotee)

cv2.imshow("Smart Vehicle Vision - YOLO", image_annotee)

cv2.waitKey(0)
cv2.destroyAllWindows()
