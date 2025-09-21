from fastapi import FastAPI
from src.api.routes.text import router as text_router
from src.api.routes.vision import router as vision_router

app = FastAPI(title="FakeNews-Detector")
app.include_router(text_router, prefix="/api/text")
app.include_router(vision_router, prefix="/api")
