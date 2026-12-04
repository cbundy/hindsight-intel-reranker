FROM python:3.13-slim-trixie

# OpenCL loader and Intel's GPU runtime (see the script for versions).
COPY scripts/install-intel-runtime.sh /tmp/install-intel-runtime.sh
RUN apt-get update && \
    apt-get install --no-install-recommends -y ocl-icd-libopencl1 curl ca-certificates && \
    /tmp/install-intel-runtime.sh && \
    apt-get purge -y curl && apt-get autoremove -y && \
    rm -rf /var/lib/apt/lists/* /tmp/install-intel-runtime.sh

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ENV RERANKER_MODEL_DIR=/models \
    RERANKER_CACHE_DIR=/cache \
    PYTHONUNBUFFERED=1

COPY reranker ./reranker

# The model is part of the image, so a container never downloads anything. To build
# with another model or revision: --build-arg MODEL_ID=... --build-arg MODEL_REVISION=...
ARG MODEL_ID=hindsight-ai/hs-rerank-1
ARG MODEL_REVISION=6bc7caf42bfcd5873ed76309cd0785cb1f550f51
ENV RERANKER_MODEL_ID=${MODEL_ID} \
    RERANKER_MODEL_REVISION=${MODEL_REVISION}
RUN python -m reranker.fetch && mkdir -p /cache && chown 1000:1000 /cache

USER 1000:1000
EXPOSE 8080
CMD ["python", "-m", "reranker"]
