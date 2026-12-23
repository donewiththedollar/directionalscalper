FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Prints decisions only. To trade, add --live and the BLOFIN_KEY, BLOFIN_SECRET and
# BLOFIN_PASSPHRASE variables.
CMD ["python", "-m", "directionalscalper", "--config", "configs/low.json"]
