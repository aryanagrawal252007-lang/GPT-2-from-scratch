"""Step 6: the training loop, checkpoints and the pretraining command."""

import math

import pytest
import torch
from torch.utils.data import DataLoader

from gpt2 import pretrain, sample
from gpt2.checkpoint import load_model, read_checkpoint, save_checkpoint
from gpt2.config import GPTConfig
from gpt2.data import GPTDataset
from gpt2.model import GPTModel
from gpt2.training import TrainConfig, learning_rate, mean_loss, next_token_loss, train

CFG = GPTConfig(vocab_size=97, context_length=16, emb_dim=24, n_heads=3, n_layers=2)


def loader(shuffle=True):
    return DataLoader(GPTDataset([i % 7 for i in range(200)], 16, 8), batch_size=4, shuffle=shuffle)


def fresh_model(cfg=CFG):
    torch.manual_seed(0)
    return GPTModel(cfg)


def quiet(*_):
    pass


def test_loss_is_minus_log_probability_of_the_target(small_model):
    x, y = torch.randint(0, 97, (2, 5)), torch.randint(0, 97, (2, 5))
    probs = torch.softmax(small_model(x), dim=-1)
    by_hand = -probs.gather(-1, y[..., None]).log().mean()
    torch.testing.assert_close(next_token_loss(small_model, x, y), by_hand)


def test_untrained_tied_model_guesses_evenly():
    model = fresh_model(CFG.with_(tie_weights=True)).eval()
    assert mean_loss(model, loader()) == pytest.approx(math.log(97), abs=0.1)


def test_measuring_loss_has_no_side_effects():
    model = fresh_model().train()
    before = [p.clone() for p in model.parameters()]
    mean_loss(model, loader())
    assert model.training
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_learning_rate_schedule():
    cfg = TrainConfig(peak_lr=1.0, start_lr=0.1, min_lr=0.01, warmup_fraction=0.2)
    rates = [learning_rate(s, 100, cfg) for s in range(100)]
    assert rates[0] == pytest.approx(0.1)
    assert rates[20] == max(rates) == pytest.approx(1.0)
    assert rates[-1] == pytest.approx(0.01)
    assert rates[:21] == sorted(rates[:21]) and rates[20:] == sorted(rates[20:], reverse=True)


def test_training_learns_a_simple_pattern():
    model = fresh_model(CFG.no_dropout())
    history = train(model, loader(), loader(False), TrainConfig(epochs=30, peak_lr=5e-3), log=quiet)
    assert history[0]["val_loss"] > 3 and history[-1]["val_loss"] < 0.1


def test_resumed_run_equals_uninterrupted_run(tmp_path):
    """Dropout and shuffling are on, so this fails if any state is lost."""
    cfg, path = TrainConfig(epochs=4, peak_lr=1e-3), tmp_path / "ckpt.pt"
    straight = fresh_model()
    expected = train(straight, loader(), loader(False), cfg, log=quiet)

    def crash(epoch):
        if epoch == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train(fresh_model(), loader(), loader(False), cfg, checkpoint=path, on_epoch_end=crash, log=quiet)
    torch.manual_seed(999)
    resumed = GPTModel(CFG)
    history = train(resumed, loader(), loader(False), cfg, checkpoint=path, resume=True, log=quiet)
    assert history == expected
    assert all(torch.equal(a, b) for a, b in zip(straight.parameters(), resumed.parameters()))


def test_too_little_text_is_a_clear_error():
    with pytest.raises(ValueError, match="not enough text"):
        train(fresh_model(), loader(), [], TrainConfig(), log=quiet)


@pytest.mark.parametrize("tied", [False, True])
def test_checkpoint_round_trip(tmp_path, tied):
    model = fresh_model(CFG.with_(tie_weights=tied)).eval()
    save_checkpoint(tmp_path / "m.pt", model)
    loaded = load_model(tmp_path / "m.pt")
    x = torch.randint(0, 97, (1, 8))
    assert loaded.cfg == model.cfg and torch.equal(loaded(x), model(x))
    assert (loaded.out_head.weight is loaded.tok_emb.weight) == tied


def test_pretrain_and_sample_commands(tmp_path, capsys):
    text, out = tmp_path / "t.txt", tmp_path / "run"
    text.write_text("The cat sat on the mat. " * 60)
    args = ["--text", str(text), "--context-length", "16", "--out", str(out), "--epochs"]
    pretrain.main(args + ["1"])
    assert (out / "loss.png").stat().st_size > 0
    with pytest.raises(SystemExit, match="already exists"):
        pretrain.main(args + ["1"])
    pretrain.main(args + ["2", "--resume"])
    assert read_checkpoint(out / "checkpoint.pt")["epoch"] == 2
    capsys.readouterr()
    sample.main([str(out / "checkpoint.pt"), "The cat", "--max-new-tokens", "5", "--seed", "1"])
    assert capsys.readouterr().out.startswith("The cat")
