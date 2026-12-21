import pytest
import torch

from Model import CustomLLM, LLMTrainer, SimpleTokenizer


def test_short_context_and_invalid_samples() -> None:
    tokenizer = SimpleTokenizer()
    model = CustomLLM(
        tokenizer.vocab_size, d_model=8, num_heads=2, num_layers=1, d_ff=16, max_seq_len=3
    )
    trainer = LLMTrainer(model, tokenizer, device="cpu")
    x, y = trainer.prepare_batch(["abcdefgh", "ab"])
    assert x.shape == y.shape == (2, 3)
    assert y.tolist()[1][-2:] == [-1, -1]
    for inputs in ([], [""], ["a"], ["ab", "a"]):
        with pytest.raises(ValueError):
            trainer.prepare_batch(inputs)
    for temperature in (0, float("nan"), float("inf"), -1):
        with pytest.raises(ValueError):
            model.generate(x, 1, temperature=temperature)
    with pytest.raises(ValueError):
        model.generate(x, 2, top_k=0)
    with pytest.raises(ValueError):
        model.generate(torch.empty(1, 0, dtype=torch.long), 1)
    assert model.generate(x, 2, top_k=1).shape == (2, 5)
