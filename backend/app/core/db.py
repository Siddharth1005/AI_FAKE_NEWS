import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Get PostgreSQL connection string from environment or default to user's provided Neon database URL
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://neondb_owner:npg_T5iQ2AZSOdID@ep-nameless-water-aqa0hifn-pooler.c-8.us-east-1.aws.neon.tech/neondb?sslmode=require&channel_binding=require"
)

engine = None
SessionLocal = None

try:
    print("Testing connection to Neon PostgreSQL pool...")
    # Attempt to create and connect engine
    engine = create_engine(
        DATABASE_URL, 
        pool_pre_ping=True,
        pool_recycle=3600
    )
    # Perform a quick liveness connection check
    with engine.connect() as conn:
        print("Successfully connected to Neon PostgreSQL!")
except Exception as e:
    print(f"Neon PostgreSQL connection failed: {e}")
    print("Falling back to local SQLite database to maintain robust, offline-first dashboard operations.")
    
    # Define fallback path in the backend folder
    current_dir = os.path.dirname(os.path.abspath(__file__))
    fallback_db_path = os.path.abspath(os.path.join(current_dir, "..", "..", "trident_fallback.db"))
    
    engine = create_engine(
        f"sqlite:///{fallback_db_path}",
        connect_args={"check_same_thread": False}
    )

# SessionLocal class for instantiating database sessions
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Dependency generator to inject DB session into FastAPI endpoints
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
