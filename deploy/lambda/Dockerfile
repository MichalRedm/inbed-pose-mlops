FROM public.ecr.aws/lambda/python:3.12

ENV MODEL_PATH=/var/task/artifacts/model.onnx

COPY deploy/lambda/requirements.txt ${LAMBDA_TASK_ROOT}/requirements.txt
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

RUN mkdir -p ${LAMBDA_TASK_ROOT}/src/serving ${LAMBDA_TASK_ROOT}/artifacts && \
    touch ${LAMBDA_TASK_ROOT}/src/__init__.py ${LAMBDA_TASK_ROOT}/src/serving/__init__.py

COPY src/serving/schemas.py ${LAMBDA_TASK_ROOT}/src/serving/schemas.py
COPY src/serving/onnx_predictor.py ${LAMBDA_TASK_ROOT}/src/serving/onnx_predictor.py
COPY deploy/lambda/handler.py ${LAMBDA_TASK_ROOT}/handler.py
COPY artifacts/model.onnx ${LAMBDA_TASK_ROOT}/artifacts/model.onnx

CMD ["handler.handler"]
