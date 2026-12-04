# Image for the prediction API.
# The build context is the api/ folder, so paths below are relative to it:
#     docker build -t netflix-survival-api ./api
#     docker run -p 8000:8000 -e MODEL_SOURCE=dummy netflix-survival-api

FROM python:3.12-slim

# LightGBM needs this system library to run.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install libraries first: this layer is reused unless requirements.txt changes.
COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Then copy the code, so that it is importable as the package "api".
COPY . api/

# Where the API looks for the model and writes the prediction log (Compose overrides these).
ENV MLFLOW_TRACKING_URI=http://mlflow:5000 \
    PREDICTION_LOG_DIR=/app/monitoring/logs/predictions

EXPOSE 8000

# Start the API when the container starts.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
