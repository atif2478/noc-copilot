FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    MLFLOW_TRACKING_URI=sqlite:////app/mlruns/mlflow.db \
    EMBEDDING_CACHE=/app/cache

# scikit-learn needs OpenMP, which the slim image leaves out.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src src
COPY docs/runbooks docs/runbooks
COPY .streamlit .streamlit

# Run as an ordinary user, not as root.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p data models mlruns cache && chown -R app /app
USER app

EXPOSE 8000 8501
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
