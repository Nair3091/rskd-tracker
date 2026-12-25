FROM python:3.14-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY tracker tracker
COPY service service
COPY models models
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]