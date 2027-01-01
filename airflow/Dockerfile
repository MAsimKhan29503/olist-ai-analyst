FROM apache/airflow:3.4.1

COPY requirements-ml.txt /tmp/requirements-ml.txt
RUN python -m venv /home/airflow/ml-venv \
 && /home/airflow/ml-venv/bin/pip install --no-cache-dir -r /tmp/requirements-ml.txt