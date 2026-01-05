# Base image

FROM python:3.10-slim

# Set working directory inside container

WORKDIR /app

# Copy requirements and install dependencies

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and artifacts

COPY src/ src/
COPY app/ app/
COPY data/ data/
COPY mlruns/ mlruns/

# Expose FastAPI port

EXPOSE 8000

# Start FastAPI using uvicorn

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
