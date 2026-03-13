from ultralytics import YOLO
m = YOLO("models/sign_best.pt")
print(m.names)