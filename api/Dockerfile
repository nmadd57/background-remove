FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY cutout.py server.py ./
RUN useradd --create-home app && mkdir /models && chown app /models
USER app
ENV BG_HOST=0.0.0.0 BG_MODEL_DIR=/models
VOLUME /models
EXPOSE 8080
HEALTHCHECK --start-period=5m CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8080/health')"
CMD ["python", "server.py"]
