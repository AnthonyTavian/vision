from fastapi import FastAPI
from app.routers import detection

app = FastAPI(
    title="Vision API",
    description="API for image processing and analysis",
    version="1.0.0",
)

app.include_router(detection.router)

@app.get("/health")
def health_check():
    return {"status": "ok"}