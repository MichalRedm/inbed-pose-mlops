FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/artifacts/model.onnx

COPY deploy/vm/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

RUN mkdir -p /app/src/serving /app/artifacts && \
    touch /app/src/__init__.py /app/src/serving/__init__.py

COPY src/serving/schemas.py /app/src/serving/schemas.py
COPY src/serving/onnx_predictor.py /app/src/serving/onnx_predictor.py
COPY src/serving/fastapi_app.py /app/src/serving/fastapi_app.py
COPY artifacts/model.onnx /app/artifacts/model.onnx

EXPOSE 8000

CMD ["uvicorn", "src.serving.fastapi_app:app", "--host", "0.0.0.0", "--port", "8000"]
