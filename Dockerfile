FROM python:3.12-slim

WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir .

ENV TONGPIN_DATA_DIR=/data
RUN mkdir -p /data

EXPOSE 8060
CMD ["tongpin"]

