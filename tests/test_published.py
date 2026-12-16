import functools
import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import torch

from gpt2 import publish, published
from gpt2.checkpoint import load_model, read_checkpoint, save_checkpoint
from gpt2.config import GPTConfig
from gpt2.model import GPTModel
from gpt2.published import ModelNotFound, find_model


def save_small_model(path, **changes):
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=97, context_length=16, emb_dim=24, n_heads=3, n_layers=2, **changes)
    model = GPTModel(cfg.no_dropout()).eval()
    save_checkpoint(path, model, **({"labels": ["no", "yes"]} if cfg.num_classes else {}))
    return model


@pytest.fixture
def github(tmp_path, monkeypatch):
    """A local stand-in for GitHub: publish two models there, then forget the originals."""
    trained = {"assistant": tmp_path / "runs/a.pt", "spam": tmp_path / "runs/s.pt"}
    models = {"assistant": save_small_model(trained["assistant"], tie_weights=True),
              "spam": save_small_model(trained["spam"], num_classes=2)}
    for module in (published, publish):
        monkeypatch.setattr(module, "TRAINED", trained)
        monkeypatch.setattr(module, "LIST", tmp_path / "published.json")
    monkeypatch.setattr(published, "MODELS_DIR", tmp_path / "models")
    uploads = tmp_path / "web/releases/download"
    publish.main(["assistant", "spam", "--release", "v1", "--out", str(uploads)])
    for path in trained.values():
        path.unlink()

    requests = []

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            requests.append(self.path)

    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=tmp_path / "web"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(published, "REPO", f"http://127.0.0.1:{server.server_port}")
    yield type("GitHub", (), dict(models=models, uploads=uploads / "v1", requests=requests,
                                  trained=trained, list=tmp_path / "published.json"))
    server.shutdown()


@pytest.mark.parametrize("name", ["assistant", "spam"])
def test_published_model_gives_the_same_scores(github, name):
    path = find_model(name)
    ids = torch.randint(0, 97, (2, 10))
    loaded = load_model(path)
    assert loaded.tok_emb.weight.dtype == torch.float32
    torch.testing.assert_close(loaded(ids), github.models[name](ids), atol=5e-3, rtol=5e-3)
    assert (loaded.out_head.weight is loaded.tok_emb.weight) == (name == "assistant")
    assert read_checkpoint(path).get("labels") == (["no", "yes"] if name == "spam" else None)


def test_downloads_only_once(github):
    assert find_model("assistant") == find_model("assistant")
    assert len(github.requests) == 1


def test_a_changed_file_is_refused_and_removed(github):
    file = github.uploads / "assistant.safetensors"
    file.write_bytes(file.read_bytes()[:-1] + b"x")
    with pytest.raises(ModelNotFound, match="damaged or was replaced"):
        find_model("assistant")
    assert not [p for p in (github.list.parent / "models").rglob("*") if p.is_file()]


def test_your_own_model_comes_first(github):
    save_small_model(github.trained["assistant"])
    assert find_model("assistant") == github.trained["assistant"]
    assert github.requests == []


def test_problems_are_explained(github):
    (github.uploads / "spam.safetensors").unlink()
    with pytest.raises(ModelNotFound, match="404.*gpt2.finetune_spam"):
        find_model("spam")
    github.list.write_text(json.dumps({"release": "v1", "files": {}}))
    with pytest.raises(ModelNotFound, match="not published"):
        find_model("assistant")
    with pytest.raises(ModelNotFound, match="neither a file"):
        find_model("no/such/file.pt")


def test_the_real_list_is_complete():
    real = json.loads((Path(published.__file__).with_name("published.json")).read_text())
    assert real["release"]
    for name, file in real["files"].items():
        assert name in published.TRAIN_COMMANDS and len(file["sha256"]) == 64
