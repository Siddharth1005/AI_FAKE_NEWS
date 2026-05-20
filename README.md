# Trident Engine

Trident Engine is a production-ready, enterprise-grade AI-powered News Detection & Verification Platform. It uses a multi-agent LangGraph system powered by LLMs to analyze structural context, media forensics, and dynamic network propagation.

## Prerequisites
- **Docker & Docker Compose**: Required for running the databases (Postgres, Neo4j, Qdrant) and message broker (Redis).
- **Python 3.11+**: Required for the FastAPI backend.
- **Node.js 18+ & npm**: Required for the Next.js frontend.

---

## Step 1: Start the Infrastructure

The infrastructure relies on Docker Compose to spin up the required databases and services.

1. Open your terminal.
2. Navigate to the infrastructure folder:
   ```bash
   cd infrastructure
   ```
3. Start the services in the background:
   ```bash
   docker-compose up -d
   ```
*(This will start PostgreSQL on port 5432, Redis on 6379, Neo4j on 7474/7687, and Qdrant on 6333).*

---

## Step 2: Start the Backend (FastAPI & Celery)

The backend handles the API routing and the LangGraph multi-agent synthesis.

1. Open a new terminal window.
2. Navigate to the backend directory:
   ```bash
   cd backend
   ```
3. (Recommended) Create and activate a Python virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On Mac/Linux:
   source venv/bin/activate
   ```
4. Install the backend dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Set your Anthropic API Key (required for the agents). You can do this in your terminal:
   ```bash
   # On Windows (PowerShell):
   $env:ANTHROPIC_API_KEY="your-api-key-here"
   ```
6. Start the FastAPI server:
   ```bash
   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```
   *The backend will now be running at `http://localhost:8000`. You can view the API docs at `http://localhost:8000/docs`.*

7. **Start the Celery Worker (In a separate terminal):**
   ```bash
   cd backend
   .\venv\Scripts\activate
   # On Windows, you need to use the 'solo' pool for Celery:
   celery -A app.worker.celery_app worker --pool=solo --loglevel=info
   ```

---

## Step 3: Start the Frontend (Next.js)

The frontend provides the interactive dashboard and network visualization.

1. Open a new terminal window.
2. Navigate to the frontend directory:
   ```bash
   cd frontend
   ```
3. Install the Node.js dependencies:
   ```bash
   npm install
   ```
4. Start the Next.js development server:
   ```bash
   npm run dev
   ```
   *The frontend will now be running at `http://localhost:3000`.*

---

## Usage

1. Open your browser and navigate to `http://localhost:3000`.
2. You will see the Trident Engine Dashboard.
3. Paste a news snippet or claim into the **Content Ingestion** box on the left.
4. Click **Run Analysis** to trigger the simulated LangGraph workflow.
5. The Network Graph will render the propagation matrix, and the NCI diagnostics panel will display the evaluation results.
