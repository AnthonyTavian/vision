from ultralytics import YOLO
from PIL import Image
import io
import base64

model = YOLO('yolov8x.pt')

def detect_objects(image_bytes: bytes, annotated: bool = False) -> dict:
    image = Image.open(io.BytesIO(image_bytes))
    
    results = model(image, iou=0.3)
    
    detections = []
    for result in results:
        for box in result.boxes:
            detections.append({
                "label": result.names[int(box.cls)],
                "confidence": round(float(box.conf), 2),
            })
    
    response = {"detections": detections, "total": len(detections)}
    
    if annotated:
        annotated_image = results[0].plot()
        annotated_pil = Image.fromarray(annotated_image[..., ::-1])
        buffer = io.BytesIO()
        annotated_pil.save(buffer, format="JPEG")
        buffer.seek(0)
        return {"detections": detections, "total": len(detections), "image_bytes": buffer}
    
    return response