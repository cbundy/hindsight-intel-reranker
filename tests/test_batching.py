from reranker.engine import Settings, plan_batches


def test_cpu_batches_are_longest_first_and_exact():
    plan = plan_batches([10, 300, 20, 40, 35], batch_size=2, buckets=None)
    assert plan == [([1, 3], 300, 2), ([4, 2], 35, 2), ([0], 10, 1)]


def test_gpu_batches_use_bucket_lengths_and_full_rows():
    plan = plan_batches([10, 300, 20, 40, 65], batch_size=4, buckets=(64, 128, 512))
    assert plan == [([1, 4, 3, 2], 512, 4), ([0], 64, 4)]


def test_dynamic_batches_round_up_to_the_step_and_stop_at_the_limit():
    plan = plan_batches([10, 300, 20, 40, 65, 2000], batch_size=3, step=32, limit=1024)
    assert plan == [([5, 1, 4], 1024, 3), ([3, 2, 0], 64, 3)]
    assert plan_batches([32, 33], batch_size=1, step=32, limit=1024) == [([1], 64, 1), ([0], 32, 1)]


def test_every_pair_is_scored_once():
    lengths = [(i * 37) % 500 + 8 for i in range(101)]
    plan = plan_batches(lengths, 16, (64, 128, 256, 512))
    seen = sorted(i for window, _, _ in plan for i in window)
    assert seen == list(range(101))
    assert all(seq >= max(lengths[i] for i in window) for window, seq, _ in plan)


def test_empty():
    assert plan_batches([], 16, (64,)) == []


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("RERANKER_BUCKETS", "512,64,128")
    monkeypatch.setenv("RERANKER_DEVICE", "cpu")
    s = Settings.from_env()
    assert s.buckets == (64, 128, 512) and s.device == "CPU"
    assert s.gpu_shapes == "dynamic" and s.max_tokens == 1024  # the dynamic limit, not the largest bucket
    monkeypatch.setenv("RERANKER_GPU_SHAPES", "static")
    assert Settings.from_env().max_tokens == 512
    monkeypatch.setenv("RERANKER_GPU_SHAPES", "dynamic")
    monkeypatch.setenv("RERANKER_MAX_TOKENS", "2048")
    assert Settings.from_env().max_tokens == 2048
