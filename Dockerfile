FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/srv/src
WORKDIR /srv
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
# the whole package, run from source (web/ is found beside src/); nothing under engines/ is imported here
COPY src src
COPY web web
RUN useradd --create-home --uid 1000 web
USER web
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=2)"
CMD ["uvicorn", "ricardovsky.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
