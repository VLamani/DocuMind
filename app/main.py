from fastapi import FastAPI

from app.api.routes import router

app = FastAPI(title="DocuMind API")
app.include_router(router)