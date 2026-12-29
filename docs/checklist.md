# Project checklist

"Tested" means it was run and checked in a Linux test environment with the real
TimescaleDB and pgvector extensions. "Not run yet" means the code is written, but that
part still needs to be tried on a real machine.

## Done and tested

- [x] Problem statement
- [x] Simulator: 10 towers, 180 days, weekends, growth, gradual faults, harmless crowds
- [x] Database: readings, predictions, tickets, runbooks
- [x] Fault classifier: 5 experiments compared
- [x] Anomaly detector for unknown problems
- [x] One-hour traffic forecast, compared with simple methods
- [x] Evaluation per fault, with alert delay and false alarms
- [x] MLflow experiments and model registry
- [x] Quality gate: a worse model never replaces the current one
- [x] API with key, tickets, history, metrics
- [x] Live monitoring that opens one ticket per incident
- [x] Dashboard: overview, tower, tickets, assistant, model health
- [x] Engineer approval and feedback
- [x] Assistant with rule-based answers and word search
- [x] Drift check and automatic retraining
- [x] `run.ps1` on Windows: setup, start
- [x] Assistant with a real hosted LLM (Nemotron 3.5 Super VL), measured with an exam
- [x] LLM fine-tuning on a Colab GPU: accuracy from 25% to 86%
- [x] Runbook search: the right section is in the top 4 for 18 of 18 test questions
- [x] Exam that compares the LLM with the rules (tested with a stand-in LLM)
- [x] 3D map: live data, replay, tour, and faults you can cause
- [x] 44 automated tests

## Written, not run yet

- [ ] Meaning search with the real embedding model (tested with a stand-in model only)
- [ ] Full Docker setup with the official images (built and run end to end with stand-in
      base images: training, API, dashboard, live data, retraining)
- [ ] Grafana dashboard (its six queries were tested with a real Prometheus)
- [ ] Kubernetes (the file was validated)
- [ ] GitHub Actions (runs by itself after the first push)

## Not included

- Kafka: the replay writes straight to the database, which is enough for 10 towers
- Public cloud hosting
- User accounts and roles
- Real operator data
