"""The real model. Needs the model files: set RERANKER_MODEL_DIR to a folder that has them
(or that they may be downloaded to). Skipped otherwise."""

import os

import pytest

from reranker.engine import Reranker, Settings
from reranker.server import sigmoid

pytestmark = pytest.mark.skipif(not os.environ.get("RERANKER_MODEL_DIR"), reason="RERANKER_MODEL_DIR not set")

# The example on the model card, with the scores it gives for sentence-transformers.
QUERY = "¿Qué app de presupuesto estoy creando?"
DOCS = ["El usuario quiere tooltips en su app de presupuesto.", "El usuario corre los domingos por la mañana."]
CARD_SCORES = [0.9647, 0.0003]


@pytest.fixture(scope="module", params=["cpu", "gpu-path-dynamic", "gpu-path-static"])
def reranker(request, tmp_path_factory):
    settings = Settings.from_env()
    settings.cache_dir = str(tmp_path_factory.mktemp("cache"))
    if request.param == "cpu":
        settings.device = "CPU"
    else:
        # The GPU code paths (the dynamic graph, and one graph per fixed shape) on OpenVINO's
        # CPU device, so they are tested on machines without an Intel GPU. FP32: the CPU
        # device has no FP16.
        settings.device, settings.openvino_device, settings.precision = "GPU", "CPU", "FP32"
        settings.gpu_shapes = request.param.rsplit("-", 1)[1]
        settings.buckets, settings.batch_size = (64, 128), 4
        settings.max_length = 128
    return Reranker(settings)


def test_matches_the_model_card(reranker):
    scores = [sigmoid(s) for s in reranker.score(QUERY, DOCS)]
    assert scores == pytest.approx(CARD_SCORES, abs=0.02)


def test_order_and_batching_do_not_change_scores(reranker):
    filler = [f"Nota {i}: " + "el usuario habla de otra cosa. " * (i % 7 + 1) for i in range(9)]
    texts = filler[:4] + [DOCS[1]] + filler[4:] + [DOCS[0]]
    scores = reranker.score(QUERY, texts)
    alone = reranker.score(QUERY, DOCS)
    assert scores[-1] == pytest.approx(alone[0], abs=0.05)
    assert scores[4] == pytest.approx(alone[1], abs=0.05)
    assert max(range(len(texts)), key=scores.__getitem__) == len(texts) - 1


def test_long_document_is_truncated_not_rejected(reranker):
    scores = reranker.score(QUERY, [DOCS[0] + " relleno" * 5000, DOCS[1]])
    assert len(scores) == 2 and scores[0] > scores[1]


def test_empty(reranker):
    assert reranker.score(QUERY, []) == []


def test_slow_gpu_pass_is_a_fault(reranker):
    if reranker.device != "GPU":
        pytest.skip("only the GPU path has the watchdog")
    reranker.settings.batch_timeout = 1e-9
    try:
        with pytest.raises(Exception, match="forward pass took"):
            reranker.score(QUERY, DOCS)
        assert reranker.broken
    finally:
        reranker.settings.batch_timeout, reranker.broken = 10.0, False
