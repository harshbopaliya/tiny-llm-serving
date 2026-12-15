FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models
WORKDIR /app

RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

# Bake the weights into the image so the container serves fully offline.
RUN python -c "from tinyserve.model import load_pretrained; from tinyserve.tokenizer import HFTokenizer; load_pretrained('distilgpt2'); HFTokenizer('distilgpt2')"
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

RUN useradd --create-home app && chown -R app /app /models
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz')"
CMD ["uvicorn", "--factory", "tinyserve.server:build_app", "--host", "0.0.0.0", "--port", "8000"]
