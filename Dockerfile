FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --shell /bin/sh village
WORKDIR /app

COPY pyproject.toml LICENSE README.md demo.py ./
COPY village_ai ./village_ai
COPY results/village_model.json results/pointer_model.json ./results/

RUN chown -R village:village /app
USER village

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2)"

CMD ["python", "-m", "village_ai.cli", "serve", "--host", "0.0.0.0", "--port", "8080"]
