# Serving image: FastAPI + trained model. Build after training/evaluation so
# models/ and data/processed/sales.parquet exist.
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY configs/ configs/
COPY src/ src/
COPY app/ app/
COPY models/ models/
COPY outputs/ outputs/
# runtime data: sales history for lag features + the small dimension tables
COPY data/processed/sales.parquet data/processed/
COPY data/raw/stores.csv data/raw/items.csv data/raw/holidays_events.csv data/raw/

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
