import pytest
import torch

from tinyserve.generate import SamplingParams, decode_cached, decode_naive, sample_next
from tinyserve.kvcache import CacheOverflowError, KVCache
from tinyserve.model import tiny_random_model
from tinyserve.tokenizer import ByteTokenizer, StreamDecoder


@pytest.fixture(scope="module")
def model():
    m = tiny_random_model()
    m.cfg.eos_token_id = -1  # random model: never stop early
    return m


def test_cached_logits_match_full_recompute(model):
    ids = torch.randint(0, 256, (1, 20))
    full = model(ids)  # one pass, no cache
    cache = model.new_cache(64)
    prefill = model(ids[:, :12], cache)  # prefill 12 tokens, then decode one at a time
    steps = [model(ids[:, i : i + 1], cache) for i in range(12, 20)]
    cached = torch.cat([prefill, *steps], dim=1)
    assert torch.allclose(full, cached, atol=1e-5)
    assert cache.length == 20


def test_greedy_decoding_identical_with_and_without_cache(model):
    params = SamplingParams(max_new_tokens=40)
    prompt = ByteTokenizer().encode("hello world")
    assert list(decode_cached(model, prompt, params)) == list(decode_naive(model, prompt, params))


def test_seeded_sampling_is_reproducible(model):
    params = SamplingParams(max_new_tokens=20, temperature=0.9, top_k=50, top_p=0.9, seed=7)
    prompt = [1, 2, 3]
    a = list(decode_cached(model, prompt, params))
    assert a == list(decode_cached(model, prompt, params))
    assert a == list(decode_naive(model, prompt, params))


def test_respects_token_budget_and_stop_callback(model):
    assert len(list(decode_cached(model, [1, 2], SamplingParams(max_new_tokens=7)))) == 7
    calls = iter(range(100))
    out = list(decode_cached(model, [1, 2], SamplingParams(max_new_tokens=50), lambda: next(calls) >= 3))
    assert len(out) == 3


def test_eos_stops_generation():
    m = tiny_random_model()
    first = next(iter(decode_cached(m, [5, 6], SamplingParams(max_new_tokens=1))))
    m.cfg.eos_token_id = first  # pretend the first greedy token is EOS
    assert list(decode_cached(m, [5, 6], SamplingParams(max_new_tokens=10))) == [first]


def test_kvcache_overflow_and_size():
    c = KVCache(n_layer=2, n_head=4, head_dim=16, max_seq=8)
    assert c.nbytes == 2 * 2 * 4 * 8 * 16 * 4
    k = torch.zeros(1, 4, 8, 16)
    c.update(0, k, k)
    c.advance(8)
    with pytest.raises(CacheOverflowError):
        c.update(0, k[:, :, :1], k[:, :, :1])


def test_top_p_keeps_only_nucleus():
    logits = torch.tensor([10.0, 9.0, -10.0, -10.0])
    rng = torch.Generator().manual_seed(0)
    picks = {sample_next(logits, SamplingParams(temperature=1.0, top_p=0.5), [], rng) for _ in range(50)}
    assert picks == {0}


def test_stream_decoder_never_emits_partial_utf8():
    tok = ByteTokenizer()
    dec = StreamDecoder(tok)
    deltas = [dec.push(b) for b in "héllo ✓".encode()]
    assert "�" not in "".join(deltas)
    assert "".join(deltas) == "héllo ✓"
