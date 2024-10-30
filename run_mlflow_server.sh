#!/bin/bash
# chmod +x run_mlflow_server.sh
source .env
export DEFAULT_BUCKET_NAME=$DEFAULT_BUCKET_NAME
export MLFLOW_TRACKING_URI=postgresql+psycopg2://$POSTGRES_USER:$POSTGRES_PASSWORD@$POSTGRES_HOST:$POSTGRES_PORT/$POSTGRES_DB_MLFLOW

mlflow ui --backend-store-uri $MLFLOW_TRACKING_URI --default-artifact-root $DEFAULT_BUCKET_NAME \
  --host 0.0.0.0 --port 5000
