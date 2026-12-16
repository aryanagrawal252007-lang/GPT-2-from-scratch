"""Turn a GPT into a text classifier.

    python -m gpt2.classifier spam "You won a free prize, call now!"
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .checkpoint import build_model, pick_device, read_checkpoint
from .model import GPTModel
from .published import ModelNotFound, find_model
from .tokenizers import END_OF_TEXT_ID, get_tokenizer

PAD_ID = END_OF_TEXT_ID  # never occurs inside a message, see GPT2Tokenizer.encode


def to_classifier(model: GPTModel, num_classes: int, trainable_blocks: int = 1) -> GPTModel:
    """Replace the output layer and freeze everything except the top of the network.

    The lower blocks hold general knowledge of English, which is already good. Training
    only the last block(s) is much faster and less prone to overfitting.
    """
    for p in model.parameters():
        p.requires_grad = False
    model.out_head = nn.Linear(model.cfg.emb_dim, num_classes, device=model.device)
    model.cfg = model.cfg.with_(num_classes=num_classes, tie_weights=False)
    blocks = model.trf_blocks[len(model.trf_blocks) - trainable_blocks :]
    for module in (*blocks, model.final_norm):
        for p in module.parameters():
            p.requires_grad = True
    return model


def pad_batch(token_lists: list[list[int]], max_length: int) -> torch.Tensor:
    """Cut to `max_length`, then fill up to the longest text in this batch."""
    token_lists = [ids[:max_length] or [PAD_ID] for ids in token_lists]
    longest = max(map(len, token_lists))
    return torch.tensor([ids + [PAD_ID] * (longest - len(ids)) for ids in token_lists])


def class_logits(model: GPTModel, inputs: torch.Tensor) -> torch.Tensor:
    """(batch, tokens) -> (batch, classes), read at the last real token of each text.

    Attention only looks back, so the last token is the only one that has seen the whole
    message. Reading there, and not at the padding, also means that padding cannot
    influence the answer: a text gets the same score alone or in any batch.
    """
    last = ((inputs != PAD_ID).sum(dim=1) - 1).clamp(min=0)
    return model(inputs)[torch.arange(len(inputs), device=inputs.device), last]


def classification_loss(model, inputs, labels) -> torch.Tensor:
    # Accuracy cannot be used for training: it jumps from wrong to right, so it has no
    # gradient to follow. Cross entropy improves smoothly and takes accuracy along.
    return F.cross_entropy(class_logits(model, inputs), labels)


class TextClassifier:
    """A trained two-label model together with its tokenizer, label names and cut-off.

    A text gets the second label ("spam") if its score reaches `threshold`. Raising it
    means fewer false alarms but more missed spam.
    """

    def __init__(self, model: GPTModel, labels: list[str], threshold: float = 0.5):
        self.model = model.eval()
        self.labels = labels
        self.threshold = threshold
        self.tokenizer = get_tokenizer()

    @classmethod
    def load(cls, path: str | Path, device="cpu") -> "TextClassifier":
        saved = read_checkpoint(path)
        return cls(build_model(saved, device), saved["labels"])

    @torch.inference_mode()
    def scores(self, texts: list[str], batch_size: int = 32) -> list[float]:
        """Probability of the second label for every text, in the order given."""
        ids = [self.tokenizer.encode(t) for t in texts]
        scores = [0.0] * len(texts)
        # Texts of similar length go together, so little time is spent on padding
        order = sorted(range(len(texts)), key=lambda i: len(ids[i]))
        for start in range(0, len(order), batch_size):
            chosen = order[start : start + batch_size]
            inputs = pad_batch([ids[i] for i in chosen], self.model.cfg.context_length)
            probs = torch.softmax(class_logits(self.model, inputs.to(self.model.device)), dim=-1)
            for i, p in zip(chosen, probs[:, 1].tolist()):
                scores[i] = p
        return scores

    def __call__(self, texts: list[str]) -> list[tuple[str, float]]:
        """Return (label, score) for every text."""
        return [(self.labels[s >= self.threshold], s) for s in self.scores(texts)]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Classify texts with a fine-tuned model")
    p.add_argument("model", help='"spam", or a file written by gpt2.finetune_spam')
    p.add_argument("text", nargs="+")
    args = p.parse_args(argv)
    try:
        classifier = TextClassifier.load(find_model(args.model), pick_device())
    except ModelNotFound as error:
        raise SystemExit(str(error))
    for text, (label, score) in zip(args.text, classifier(args.text)):
        print(f"{label:>8}  (spam score {score:4.0%})  {text}")


if __name__ == "__main__":
    main()
