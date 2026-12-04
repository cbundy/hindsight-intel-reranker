"""Download the model into RERANKER_MODEL_DIR: ``python -m reranker.fetch`` (the image build runs it)."""

import logging

from .engine import Settings, fetch_model

logging.basicConfig(level=logging.INFO, format="%(message)s")
s = Settings.from_env()
print(fetch_model(s.model_id, s.model_revision, s.model_dir))
