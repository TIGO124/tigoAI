import json

import torch

from tigoai import paths
from tigoai.model import ModelConfig
from tigoai.optim import lr_multiplier
from tigoai.trainer import RunConfig, Trainer

CFG = ModelConfig(vocab_size=64, seq_len=16, n_layer=2, n_head=2, d_model=32, d_ff=64)
OPTIM = {
    "muon": {"matrix_lr": 0.02, "embed_lr": 0.01, "momentum": 0.95, "weight_decay": 0.0},
    "adamw": {"lr": 0.01, "embed_lr": 0.01, "weight_decay": 0.0, "betas": [0.9, 0.95]},
}


class RandomData:
    """Adim numarasindan belirlenen sahte veri (gercek veri saglayicisi gibi durumsuz)."""

    def __init__(self, micro_batch=4, stop_file=None, stop_after_step=None):
        self.mb, self.stop_file, self.stop_after = micro_batch, stop_file, stop_after_step

    def batch(self, step, micro):
        g = torch.Generator().manual_seed(step * 100 + micro)
        t = torch.randint(0, CFG.vocab_size, (self.mb, CFG.seq_len + 1), generator=g)
        if self.stop_file is not None and step == self.stop_after:
            self.stop_file.touch()
        return t[:, :-1], t[:, 1:], self.mb * CFG.seq_len


class FixedData:
    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.t = torch.randint(0, CFG.vocab_size, (4, CFG.seq_len + 1), generator=g)

    def batch(self, step, micro):
        return self.t[:, :-1], self.t[:, 1:], self.t[:, 1:].numel()


def run_cfg(name, steps, optim="muon", accum=2):
    return RunConfig(run=name, kind="pretrain", preset="test", optim=optim,
                     target_tokens=steps * accum * 4 * CFG.seq_len, micro_batch=4,
                     tokens_per_step=accum * 4 * CFG.seq_len, seq_len=CFG.seq_len,
                     min_warmup_steps=2, log_every=1, eval_every=10_000, sample_every=10_000)


def make_trainer(tmp_path, rc, data, optim="muon"):
    return Trainer(rc, CFG, data, OPTIM[optim], device="cpu", ckpt_root=tmp_path / "ckpt",
                   log_dir=tmp_path / "logs", echo=False)


def test_overfits_single_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "MODEL_DIR", tmp_path / "models")
    for optim in ("muon", "adamw"):
        rc = run_cfg(f"ezber-{optim}", 120, optim, accum=1)
        tr = make_trainer(tmp_path, rc, FixedData(), optim)
        first, _ = tr.train_step()
        for _ in range(119):
            last, _ = tr.train_step()
        assert last < 0.3 * first, (optim, first, last)


def test_resume_is_exact(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "MODEL_DIR", tmp_path / "models")
    a = make_trainer(tmp_path / "a", run_cfg("r", 6), RandomData())
    assert a.run() == "bitti"

    stop = tmp_path / "b" / "logs" / "DUR"
    b = make_trainer(tmp_path / "b", run_cfg("r", 6), RandomData(stop_file=stop, stop_after_step=2))
    assert b.run() == "durdu" and b.step == 3
    c = make_trainer(tmp_path / "b", run_cfg("r", 6), RandomData())
    assert c.step == 3
    assert c.run() == "bitti"

    for k, v in a.model.state_dict().items():
        assert torch.equal(v, c.model.state_dict()[k]), k
    log_a = [json.loads(l) for l in open(tmp_path / "a" / "logs" / "r.jsonl", encoding="utf-8")]
    log_b = [json.loads(l) for l in open(tmp_path / "b" / "logs" / "r.jsonl", encoding="utf-8")]
    losses = lambda log: [r["loss"] for r in log if "loss" in r]
    assert losses(log_a) == losses(log_b)
    assert (tmp_path / "models" / "r.pt").exists()


def test_oom_halves_micro_batch_and_keeps_rows(tmp_path, monkeypatch):
    import numpy as np

    from tigoai.dataset import PretrainData

    (np.arange(0, 16 * 64 + 1) % CFG.vocab_size).astype(np.uint16).tofile(tmp_path / "d.bin")
    data = PretrainData([(tmp_path / "d.bin", 1)], CFG.seq_len, micro_batch=4, grad_accum=2)
    rows_before = torch.cat([data.batch(1, m)[0] for m in range(2)])
    tr = make_trainer(tmp_path, run_cfg("oom", 4), data)
    real, calls = tr._train_step, []

    def flaky():
        calls.append(tr.rc.micro_batch)
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError("test")
        return real()

    monkeypatch.setattr(tr, "_train_step", flaky)
    tr.train_step()
    assert calls == [4, 2] and tr.rc.grad_accum == 4 and tr.rc.step_tokens == 2 * 4 * CFG.seq_len
    rows_after = torch.cat([data.batch(1, m)[0] for m in range(4)])
    assert torch.equal(rows_before, rows_after)  # ayni adim ayni satirlar


def test_data_windows_grow_only_when_allowed(tmp_path):
    import numpy as np
    import pytest

    from tigoai.dataset import PretrainData

    path = tmp_path / "d.bin"
    (np.arange(0, 16 * 64 + 1) % CFG.vocab_size).astype(np.uint16).tofile(path)  # 64 pencere
    assert PretrainData([(path, 1)], CFG.seq_len, 4, 2, limits=[40]).n_windows == [40]
    assert PretrainData([(path, 1)], CFG.seq_len, 4, 2, limits=[40], grow=True).n_windows == [64]
    with pytest.raises(ValueError):  # veri kuculduyse buyutme de reddeder
        PretrainData([(path, 1)], CFG.seq_len, 4, 2, limits=[100], grow=True)


def test_resume_logs_target_and_data_growth(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "MODEL_DIR", tmp_path / "models")
    stop = tmp_path / "logs" / "DUR"
    rc = run_cfg("g", 6)
    rc.data_windows = [40, 5]
    assert make_trainer(tmp_path, rc, RandomData(stop_file=stop, stop_after_step=1)).run() == "durdu"
    rc2 = run_cfg("g", 12)  # hedef iki katina, veri buyudu
    rc2.data_windows = [64, 5]
    b = make_trainer(tmp_path, rc2, RandomData())
    log = [json.loads(l) for l in open(tmp_path / "logs" / "g.jsonl", encoding="utf-8")]
    events = [(r["olay"], r["eski"], r["yeni"]) for r in log if "olay" in r]
    assert events == [("hedef_guncellendi", rc.target_tokens, rc2.target_tokens),
                      ("veri_genisledi", [40, 5], [64, 5])]
    assert b.step == 2 and b.run() == "bitti" and b.step == 12
    assert json.loads((tmp_path / "ckpt" / "g" / "run.json").read_text(encoding="utf-8"))["data_windows"] == [64, 5]


def test_summary_eta_uses_run_average_speed(tmp_path):
    tr = make_trainer(tmp_path, run_cfg("eta", 100), RandomData())
    st = tr.rc.step_tokens
    tr.step, tr.tokens, tr.train_seconds = 50, 50 * st, 50 * 7.5  # tum kosu: 7.5 sn/adim
    tr._write_summary("durdu", 40, 40 * st, seconds=750.0)  # bu oturum yavas (oyun acik): 75 sn/adim
    tr.train_seconds = 0.0  # egitim suresi yoksa oturum hizina duser
    tr._write_summary("durdu", 40, 40 * st, seconds=750.0)
    lines = (tmp_path / "logs" / "gece_ozeti.txt").read_text(encoding="utf-8").splitlines()
    assert [line.rsplit("kalan ~", 1)[1] for line in lines] == ["0sa 06dk GPU", "1sa 02dk GPU"]


def test_step_eta_matches_summary(tmp_path, monkeypatch):
    stop = tmp_path / "logs" / "DUR"
    tr = make_trainer(tmp_path, run_cfg("eta-adim", 4), RandomData(stop_file=stop, stop_after_step=1))
    tr.train_seconds = 120.0  # onceki oturumlar yavas: ortalama ~1 token/sn, bu oturumun anlik hizi binlerce
    lines = []
    monkeypatch.setattr(tr, "_log_line", lines.append)
    assert tr.run() == "durdu" and tr.step == 2
    etas = [line.rsplit("kalan ~", 1)[1] for line in lines if line.startswith("adim ")]
    assert etas == ["0sa 06dk", "0sa 02dk"]  # anlik hizla ikisi de "0sa 00dk" olurdu
    assert lines[-1].endswith("kalan ~0sa 02dk GPU")  # ozet son adim satiriyla ayni


def test_job_grows_data_only_after_prep_finished(monkeypatch):
    from tigoai import data_prep, jobs

    grows = []

    class FakeTrainer:
        def run(self, deadline):
            return "durdu"

    def fake_build(*args, grow_data=False, **kwargs):
        grows.append(grow_data)
        return FakeTrainer()

    monkeypatch.setattr(jobs, "wait_for_data", lambda job, deadline: True)
    monkeypatch.setattr(jobs, "build_pretrain_trainer", fake_build)
    job = {"ad": "x", "tur": "pretrain", "preset": "mini", "optim": "muon", "tokens": "1M", "tam_veri": True}
    for lock, complete in ((123, True), (None, False), (None, True)):  # calisiyor, yarim, bitti
        monkeypatch.setattr(data_prep, "lock_pid", lambda: lock)
        monkeypatch.setattr(data_prep, "is_complete", lambda target: complete)
        assert jobs.run_job(job, {"bitti": {}}, None) == "durdu"
    jobs.run_job({**job, "tam_veri": False}, {"bitti": {}}, None)  # kisa isler hic buyumez
    assert grows == [False, False, True, False]


def test_resumed_job_waits_for_running_prep(tmp_path, monkeypatch):
    from datetime import datetime, timedelta

    from tigoai import data_prep, jobs

    monkeypatch.setattr(paths, "CKPT_DIR", tmp_path)
    (tmp_path / "orta").mkdir()
    (tmp_path / "orta" / "latest.pt").touch()
    locks, sleeps = [123, 123, None], []
    monkeypatch.setattr(data_prep, "lock_pid", lambda: locks.pop(0))
    monkeypatch.setattr(data_prep, "fineweb_tokens", lambda: 0)
    monkeypatch.setattr(jobs.time, "sleep", sleeps.append)
    assert jobs.wait_for_data({"ad": "orta"}, None) is True and sleeps == [120, 120]
    monkeypatch.setattr(data_prep, "lock_pid", lambda: 123)  # bitis saati gectiyse durur
    assert jobs.wait_for_data({"ad": "orta"}, datetime.now() - timedelta(minutes=1)) is False


def test_parse_deadline_formats():
    from datetime import datetime

    import pytest

    from tigoai.train import parse_deadline

    for text, hm in (("08:00", (8, 0)), ("7.30", (7, 30)), ("6", (6, 0)), (" 23:59 ", (23, 59))):
        d = parse_deadline(text)
        assert (d.hour, d.minute) == hm and d > datetime.now()
    for bad in ("sabah", "25:00", "8:75", "8-30"):
        with pytest.raises(ValueError):
            parse_deadline(bad)
    assert parse_deadline("") is None


def test_wsd_schedule():
    mults = [lr_multiplier(s, 100, 10, 0.2) for s in range(100)]
    assert mults[0] == 0.1 and mults[9] == 1.0
    assert all(m == 1.0 for m in mults[10:80])
    assert mults[79] == 1.0 and mults[99] < 0.1
    assert all(x >= y for x, y in zip(mults[80:], mults[81:]))
