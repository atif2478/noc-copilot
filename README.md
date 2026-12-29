# NOC Copilot

An assistant for the team that keeps a mobile network running. It watches cell
towers, detects faults, names the likely cause, forecasts traffic and suggests a
fix that an engineer approves or rejects.

All data comes from a simulator in this project, so the scores below show that the
approach works. They do not show how it would perform on a real network.

![Overview of all towers](docs/overview.png)

## How it works

```mermaid
flowchart LR
    S[Tower simulator] --> D[(TimescaleDB)]
    D --> T[Training and tests] --> R[Models + MLflow]
    R --> A[FastAPI]
    D <--> A
    B[Runbooks] --> A
    L[LLM, optional] <--> A
    A <--> U[Streamlit dashboard]
    A --> P[Prometheus + Grafana]
    D --> M[Drift check] -->|data changed| T
```

| Folder | Purpose |
|---|---|
| `src/simulator` | Creates tower readings with labelled faults |
| `src/db` | Tables and data loading |
| `src/models` | Features, classifier, anomaly detector, forecaster, evaluation |
| `src/pipeline` | Training with a quality gate, live replay, maintenance |
| `src/monitoring` | Live checks, tickets, drift |
| `src/assistant` | Runbook search and the assistant with its tools |
| `src/finetune` | Fine-tuning a small LLM with LoRA |
| `src/api`, `src/dashboard` | The API and the web app |
| `deploy` | Kubernetes, Prometheus and Grafana files |

## 3D map

![3D map of the city](docs/map.png)

Open the **3D map** page of the dashboard, or http://127.0.0.1:8000/map/ for the full screen.
The city is invented, but every reading, colour and verdict comes from the database and the
trained models. You can replay the past day, take a tour of the whole system, and cause a
fault to see how fast the models notice it. A caused fault is never saved.

## Results on simulated test data (the newest 27 days)

| Fault | Precision | Recall | F1 |
|---|---|---|---|
| Congestion | 0.83 | 0.85 | 0.84 |
| Hardware failure | 0.99 | 0.90 | 0.94 |
| Interference | 0.95 | 0.80 | 0.87 |

- 98% of 126 faults led to an alert, half of them within 30 minutes.
- 0.65 false alarms per tower per week.
- One-hour load forecast: average error of 3.2 load points. The best simple method has 5.5.

A small LLM (Qwen2.5, 0.5B) was fine-tuned with LoRA on 3,200 examples. All models answered
the same 400 questions, 100 per fault:

| Model | Accuracy | Macro F1 |
|---|---|---|
| Qwen2.5-0.5B, original | 25.0% | 10.4% |
| Qwen2.5-0.5B, fine-tuned | 86.0% | 86.0% |
| Random Forest (used in the app) | 89.5% | 89.7% |

The Random Forest stays in the app: it is slightly better, much faster and needs no GPU. The
LLM is used where it adds something, to explain problems and find the right runbook.

The largest gain came from asking whether a tower is slower than its load explains.
It separates real congestion from a harmless crowd.

## Run it on Windows

You need Python 3.13 and Docker Desktop. In PowerShell, in this folder:

```powershell
.\run.ps1 setup    # first time: installs, creates data, trains the models
.\run.ps1 start    # opens the API, the dashboard and live data
.\run.ps1 test     # runs all checks
```

The dashboard is at http://localhost:8501 and the API at http://127.0.0.1:8000/docs.
`setup` replaces the readings, predictions and tickets in the database.
To see the experiments: `.venv\Scripts\mlflow ui --backend-store-uri sqlite:///mlflow.db`

## Connect an LLM (optional)

Without an LLM, the assistant answers with simple rules and the runbooks. To use one,
install [Ollama](https://ollama.com), open a new terminal and run:

```powershell
.\run.ps1 llm                       # needs about 8 GB of memory
.\run.ps1 llm -Model qwen3.5:0.8b   # for a small computer
```

This downloads the model, connects it and gives it an exam next to the simple rules.
The scores go to MLflow and every answer to `models/assistant_exam.json`. To go back to
the rules, empty `LLM_MODEL` in `.env`. Restart the API after each change.

To use a hosted API instead, set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` in `.env`
and run `.venv\Scripts\python -m src.assistant.evaluate`.

The first exam had 11 questions. The rules and `nvidia/nemotron-3.5-super-vl:free` both
answered 10 correctly (one mistake in the exam itself was corrected). Both missed the same
question because the search did not find the right runbook section. The search was then
improved and harder questions were added, so later scores cannot be compared with this one.

Any other server with an OpenAI-style API and tool calling works too. A hosted service
receives your questions and the tower data that the assistant looks up.

## Run everything in Docker

```powershell
.\run.ps1 docker                # the app, about 600 MB of memory
.\run.ps1 docker -Monitoring    # adds Prometheus, Grafana and automatic retraining
.\run.ps1 docker-stop           # stops it, the data is kept
```

Run `.\run.ps1 setup` once before this: Docker uses the same database, data and models. Close
the windows of the local version first. Grafana is at http://localhost:3000 (user `admin`,
password `GRAFANA_PASSWORD` in `.env`). For Ollama, set `DOCKER_LLM_BASE_URL` in `.env`.

Docker on Windows can keep far more memory than the containers use. To limit it, create the
file `.wslconfig` in your user folder with these lines, then run `wsl --shutdown`:

```
[wsl2]
memory=3GB
swap=4GB
```

## Run on Kubernetes

For the single-node cluster in Docker Desktop:

```powershell
docker build -t noc-copilot .
kubectl create namespace noc
kubectl -n noc create secret generic noc-secrets --from-literal=DB_USER=noc --from-literal=DB_NAME=noc --from-literal=DB_PASSWORD=YOUR_PASSWORD --from-literal=API_KEY=YOUR_KEY
kubectl apply -f deploy/k8s/noc-copilot.yaml
kubectl -n noc port-forward service/dashboard 8501
```

The API becomes ready when the `setup` job has trained the models. This version shows the
loaded history; it has no live replay, Prometheus or Grafana.

## Known limits

- The faults follow rules written for this project. Real faults are messier.
- The runbooks are examples, not documents from a real operator.
- The forecast does not cover holidays or planned events.
- There is one shared API key, not separate user accounts. Use it on your own computer only.

See the [checklist](docs/checklist.md) for what is done and what is still open.
