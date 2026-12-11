FROM python:3.12-slim

WORKDIR /app

COPY requirements-lock.txt requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements-lock.txt

COPY . .
RUN pip install --no-cache-dir -e . --no-deps

EXPOSE 8000 8501

CMD ["streamlit", "run", "app/dashboard.py", "--server.port=8501", "--server.address=0.0.0.0"]
