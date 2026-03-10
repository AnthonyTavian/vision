from fastapi import APIRouter, status, HTTPException, File, UploadFile, Query
from fastapi.responses import StreamingResponse
from app.services.detection_service import detect_objects

router = APIRouter(prefix="/vision", tags=["Vision"])

@router.post("/detect", status_code=status.HTTP_200_OK)
async def detect(
    image: UploadFile = File(...),
    annotated: bool = Query(False)
):
    try:
        image_bytes = await image.read()
        response = detect_objects(image_bytes, annotated)

        if annotated:
            return StreamingResponse(response["image_bytes"], media_type="image/jpeg")

        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))