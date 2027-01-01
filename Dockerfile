# The models were saved with Python 3.14, so the image uses the same version.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# PyTorch for the CPU only: much smaller than the normal package
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY . .

# The program does not need administrator rights and writes no file
RUN useradd --uid 1000 --create-home demo
USER demo

EXPOSE 8620
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8620/api/health', timeout=4)"

CMD ["python", "run_demo.py", "--host", "0.0.0.0"]
