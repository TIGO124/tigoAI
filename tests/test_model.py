import torch
import torch.nn.functional as F

from tigoai.model import GPT, KVCache, ModelConfig, generate, load_model_file, save_model_file

CFG = ModelConfig(vocab_size=97, seq_len=64, n_layer=2, n_head=2, d_model=32, d_ff=64)


def make() -> GPT:
    torch.manual_seed(0)
    return GPT(CFG).eval()


def test_shapes_and_tied():
    m = make()
    x = torch.randint(0, 97, (2, 16))
    assert m(x).shape == (2, 16, 97)
    assert torch.isfinite(m(x, x))
    assert m.lm_head.weight is m.tok_emb.weight


def test_causal():
    m = make()
    x = torch.randint(0, 97, (1, 20))
    y = x.clone()
    y[0, 15:] = (y[0, 15:] + 1) % 97
    a, b = m(x), m(y)
    assert torch.allclose(a[0, :15], b[0, :15], atol=1e-5)
    assert not torch.allclose(a[0, 15:], b[0, 15:])


def test_kv_cache_matches_full_forward():
    m = make()
    x = torch.randint(0, 97, (1, 24))
    full = m(x)
    cache = KVCache(CFG.n_layer, CFG.seq_len)
    parts = [m(x[:, :10], cache=cache)] + [m(x[:, t : t + 1], cache=cache) for t in range(10, 24)]
    assert torch.allclose(full, torch.cat(parts, dim=1), atol=1e-4)
    cache2 = KVCache(CFG.n_layer, CFG.seq_len)
    m(x[:, :8], cache=cache2)
    chunk = m(x[:, 8:20], cache=cache2)  # pos>0 ve T>1: maske yolu
    assert torch.allclose(full[:, 8:20], chunk, atol=1e-4)


def test_chunked_loss_matches_plain():
    m = make()
    x = torch.randint(0, 97, (2, 16))
    y = torch.randint(0, 97, (2, 16))
    y[0, :5] = -1
    ref = F.cross_entropy(m(x).view(-1, 97), y.view(-1), ignore_index=-1)
    assert torch.allclose(m(x, y, loss_chunk=7), ref, atol=1e-5)
    assert torch.allclose(m(x, y, reduction="sum"), ref * (y != -1).sum(), atol=1e-3)


def test_chunked_loss_gradients():
    m = make().train()
    x, y = torch.randint(0, 97, (2, 16)), torch.randint(0, 97, (2, 16))
    m(x, y, loss_chunk=5).backward()
    g1 = m.tok_emb.weight.grad.clone()
    m.zero_grad()
    m(x, y, loss_chunk=10_000).backward()
    assert torch.allclose(g1, m.tok_emb.weight.grad, atol=1e-6)


def test_greedy_generate_matches_full_forward():
    m = make()
    ids = [5, 6, 7]
    out = list(generate(m, ids, 6, temperature=0))
    seq = list(ids)
    for _ in range(6):
        seq.append(int(m(torch.tensor([seq]))[0, -1].argmax()))
    assert out == seq[3:]


def test_generate_respects_context():
    m = make()
    out = list(generate(m, list(range(60)), 50, temperature=0))
    assert len(out) <= CFG.seq_len - 60


def test_save_load(tmp_path):
    m = make()
    save_model_file(m, tmp_path / "m.pt", {"not": 1})
    m2 = load_model_file(tmp_path / "m.pt", dtype=torch.float32)
    x = torch.randint(0, 97, (1, 12))
    assert torch.allclose(m(x), m2(x), atol=0.1)
    assert m2.meta["not"] == 1
    assert m2.rope_cos.dtype == torch.float32
    assert m2.lm_head.weight is m2.tok_emb.weight
