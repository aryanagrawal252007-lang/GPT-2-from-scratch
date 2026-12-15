"""Turning next-token scores into text ."""

import torch

from .kv_cache import KVCache


def sample_next(logits: torch.Tensor, temperature: float = 0.0, top_k: int | None = None) -> int:
    """Choose one token ID from a 1-D tensor of scores.

    temperature 0    always the best-scoring token ("greedy"): repeatable
    temperature < 1  mostly the likely tokens
    temperature > 1  more adventurous, eventually nonsense
    top_k            never consider anything outside the k best tokens
    """
    if temperature <= 0:
        return int(logits.argmax())
    if top_k and top_k < logits.shape[-1]:
        logits, candidates = torch.topk(logits, top_k)
    else:
        candidates = None
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    choice = int(torch.multinomial(probs, num_samples=1))
    return int(candidates[choice]) if candidates is not None else choice


@torch.inference_mode()
def generate_ids(
    model, prompt_ids: list[int], max_new_tokens: int, temperature=0.0, top_k=None,
    eos_id: int | None = None, use_cache: bool = True,
):
    """Yield new token IDs one by one. `eos_id` ends generation and is not yielded."""
    context = model.cfg.context_length
    ids = list(prompt_ids)[-context:]
    if not ids:
        raise ValueError("the prompt is empty")
    was_training = model.training
    model.eval()  # turns dropout off
    cache = KVCache(model.cfg, rows=1, device=model.device) if use_cache else None
    pending = ids  # tokens the cache has not seen yet
    try:
        for _ in range(max_new_tokens):
            if cache is not None and len(ids) <= context:
                batch = torch.tensor([pending], device=model.device)
                logits = model(batch, cache.view(len(pending)), last_token_only=True)
            else:
                # Out of room (or no cache): reread only the newest `context` tokens
                batch = torch.tensor([ids[-context:]], device=model.device)
                logits = model(batch, last_token_only=True)
            token = sample_next(logits[0, -1], temperature, top_k)
            if token == eos_id:
                return
            ids.append(token)
            pending = [token]
            yield token
    finally:
        model.train(was_training)


def generate_text(model, tokenizer, prompt: str, max_new_tokens=50, **options) -> str:
    """Returns only the newly generated text, without the prompt."""
    return tokenizer.decode(
        list(generate_ids(model, tokenizer.encode(prompt), max_new_tokens, **options))
    )
