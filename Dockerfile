FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app

WORKDIR /home/app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

USER app
COPY --chown=app:app src/ ./src/
COPY --chown=app:app data/transactions.csv ./data/transactions.csv

# Train with the same Python and library versions used for inference.
RUN python src/train.py

EXPOSE 7860
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "7860"]
