# Image for the monitoring dashboard (Streamlit). Build from the repo root, because the dashboard
# imports the project's src/ package:
#     docker build -f monitoring/Dockerfile -t netflix-survival-monitoring .
# docker-compose.yml mounts ./monitoring and ./data into the container, so reports written by the
# dashboard land on your machine and edits to the dashboard code show up without a rebuild.

FROM python:3.12-slim

WORKDIR /app

# Libraries first: this layer is reused unless the requirements change.
COPY monitoring/requirements.txt monitoring/requirements.txt
RUN pip install --no-cache-dir -r monitoring/requirements.txt

COPY pyproject.toml .
COPY src/ src/
COPY monitoring/*.py monitoring/

# PYTHONPATH: `streamlit run` puts only the script's folder on the import path; the dashboard imports
# the project's src/ and monitoring/ packages from /app.
ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    API_URL=http://api:8000 \
    MLFLOW_TRACKING_URI=http://mlflow:5000

EXPOSE 8501

CMD ["streamlit", "run", "monitoring/dashboard.py", "--server.port", "8501", "--server.address", "0.0.0.0", \
     "--server.headless", "true", "--browser.gatherUsageStats", "false"]
