# Project Orion: An Adaptive LLM Orchestration System

Orion is a full-stack, enterprise-ready RAG (Retrieval-Augmented Generation) system that moves beyond monolithic pipelines. At its core, Orion is a self-optimizing orchestration layer that intelligently routes user queries to the most optimal Large Language Model (LLM) based on real-time analysis of cost, latency, and query complexity.

The primary business value of Orion is its ability to deliver high-quality, context-aware answers at a fraction of the cost and time of traditional, single-model RAG systems, while providing a framework for advanced, multi-agent reasoning on critical tasks.

## 🚀 Key Features

### 🧠 Smart Query Routing
A dynamic engine that classifies incoming queries by complexity (simple, medium, complex, critical) and routes them to the most appropriate LLM (e.g., fast/cheap Groq Llama3 vs. powerful/expensive OpenAI GPT-4).

### 💰 Dynamic Cost & Latency Control
Achieves significant operational savings (50%+ in testing) and improves user experience by intelligently avoiding overuse of expensive, high-latency models for simple tasks.

### 🤖 Multi-Agent Collaboration
For "critical" queries, the system can deploy a panel of specialized AI agents (Researcher, Analyst, Referee) that collaborate and debate to produce a final, synthesized, and highly robust answer.

### 🔬 Automated Evaluation & Monitoring
Features a built-in evaluation harness to scientifically measure the performance (correctness, cost, latency) of different models and a trigger system that monitors KPIs to detect performance degradation over time.

### 🔌 Full-Stack & Asynchronous
Built on a decoupled client-server architecture with a modern React frontend and a scalable Python (FastAPI) backend, featuring asynchronous, content-aware document ingestion to prevent data duplication.

## 🏛️ System Architecture

Orion is designed as a decoupled, multi-service application. The React client communicates with a FastAPI backend, which orchestrates the various AI components and the Weaviate vector database.

```mermaid
graph TD
    subgraph "User Interface"
        A[React Frontend]
    end

    subgraph "Backend API (FastAPI)"
        B[API Endpoints </br> /query, /upload]
        C{Smart Router}
        D[Model Gateway </br> (OpenAI, Groq)]
        E[RAG Chain]
    end

    subgraph "Agentic Core (LangGraph)"
        F[Researcher]
        G[Analyst]
        H[Referee]
    end
    
    subgraph "Data Layer"
        I[Weaviate DB </br> (Docker)]
        J[Ingestion Service]
    end

    A -- HTTP Request --> B
    B --> C
    C -- Decides Provider --> D
    D -- Selects LLM --> E
    E -- Needs Context --> I
    B -- Background Task --> J
    J -- Ingests Docs --> I
    
    C -- "critical" query --> F
    F --> G
    G --> H
    H -- Final Answer --> E
```

## 🛠️ Tech Stack

| Category          | Technology                | Purpose                                                |
| :---------------- | :------------------------ | :----------------------------------------------------- |
| Backend           | Python, FastAPI, Uvicorn  | Core API server, asynchronous request handling         |
| Frontend          | React, Vite, Axios        | Modern, interactive user interface                     |
| AI / Orchestration| LangChain, LangGraph      | RAG pipeline construction, agentic workflows           |
| LLM Providers     | OpenAI (GPT-4), Groq (Llama 3) | Text generation and embedding                          |
| Vector Database   | Weaviate                  | Storing and retrieving vectorized data with hybrid search |
| DevOps & Infra    | Docker, Docker Compose    | Containerizing and managing the database service       |

## ⚙️ Local Development Setup

Follow these steps to get a local instance of Orion running.

### 1. Prerequisites

*   Python 3.9+
*   Node.js LTS (which includes npm)
*   Docker Desktop (must be running)
*   Git

### 2. Clone the Repository

```bash
git clone https://github.com/your-username/orion.git
cd orion
```

### 3. Backend & Database Setup

#### Start the Database
The `docker-compose.yml` file configures the Weaviate database. Before running, add your OpenAI API key to this file.

```bash
docker-compose up -d
```

#### Create .env File
In the project root, create a `.env` file and add your API keys:

```
OPENAI_API_KEY="sk-..."
GROQ_API_KEY="gsk_..."
```

#### Setup Python Environment
Create and activate a virtual environment.

```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

#### Install Python Dependencies

```bash
pip install -r requirements.txt
```

#### Ingest Initial Data
Run the ingestion script to populate the database.

```bash
# (Ensure you have a sample PDF in the /data folder)
python ingest_data.py
```

### 4. Frontend Setup

#### Navigate to Frontend Directory

```bash
cd frontend
```

#### Install JavaScript Dependencies

```bash
npm install
```

## ▶️ Running the Application

You will need three separate terminals running simultaneously.

### Terminal 1 (Database)
Make sure your Docker services are running.

```bash
# (In project root)
docker-compose ps
```

### Terminal 2 (Backend)
Start the FastAPI server.

```bash
# (In project root, with venv activated)
uvicorn main:app --reload
```
The API will be available at `http://localhost:8000`.

### Terminal 3 (Frontend)
Start the React development server.

```bash
# (In the /frontend directory)
npm run dev
```
The user interface will be available at `http://localhost:5173` (or the URL shown in the terminal).

## 🗺️ Project Structure

```
Orion/
├── data/                  # Sample PDFs, datasets, and manifests
├── frontend/              # The React frontend application
├── libs/                  # Core Python backend modules
│   ├── agents/            # Multi-agent graph and node logic
│   ├── eval/              # The evaluation harness
│   ├── llm_gateway/       # The unified model gateway
│   ├── monitoring/        # KPI monitoring and trigger logic
│   ├── rag/               # Ingestion, chunking, and utility services
│   └── router/            # Query classifier and router logic
├── uploads/               # Directory for user-uploaded files
├── .env                   # Local environment variables (API keys)
├── .gitignore             # Files to ignore for version control
├── docker-compose.yml     # Docker configuration for Weaviate
├── main.py                # The main FastAPI application
├── requirements.txt       # Python dependencies
└── ...
