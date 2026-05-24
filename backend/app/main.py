from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator
from app.core.db import engine
from app.models.base import Base
from app.models.user import User
from app.models.request import AnalysisRequest

# Automatically create all database tables on app startup
try:
    print("Connecting to Neon PostgreSQL and initializing tables...")
    Base.metadata.create_all(bind=engine)
    print("Database tables initialized successfully.")
except Exception as e:
    print(f"Error initializing database: {e}")

app = FastAPI(
    title="Trident Engine API",
    description="Enterprise-grade AI-powered News Detection & Verification Platform",
    version="1.0.0",
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # TODO: Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Instrument Prometheus metrics
Instrumentator().instrument(app).expose(app)

@app.get("/health")
def health_check():
    return {"status": "ok", "service": "Trident Engine"}

from app.api.router import router as api_router
app.include_router(api_router, prefix="/api/v1")
