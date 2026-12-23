import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from speechain.infer_func.causal_lm_decoding import (
    TokenSliceLogitsProcessor,
    generate_candidates,
    score_targets,
)
from speechain.module.decoder.causal_lm import CausalLMDecoder, pad_token_lists

TOKEN_SLICE, EOS = (330, 351), 350
INPUTS = [[5, 6, 7, 8, 9], [10, 11], [12, 13, 14]]


@pytest.fixture(scope="module")
def decoder(tiny_lm):
    torch.manual_seed(0)
    config = transformers.AutoConfig.from_pretrained(tiny_lm)
    decoder = CausalLMDecoder(config=config, vocab_size=360)
    # large weights make the predicted distributions far from uniform
    decoder.reset_parameters()
    with torch.no_grad():
        for param in decoder.parameters():
            param.mul_(8)
    return decoder.eval()


def greedy_search(decoder, tokens, max_len):
    """The plain implementation without cache, padding, and batch processing."""
    output = []
    for _ in range(max_len):
        with torch.no_grad():
            hidden = decoder(torch.tensor([tokens + output]))
        logits = decoder.predict(hidden[0, -1], TOKEN_SLICE)
        output.append(logits.argmax().item() + TOKEN_SLICE[0])
        if output[-1] == EOS:
            return output[:-1]
    return output


class TestPadTokenLists:
    def test_both_sides(self):
        tokens, mask = pad_token_lists([[1, 2, 3], [4]], pad_token=0)
        assert tokens.tolist() == [[1, 2, 3], [4, 0, 0]]
        assert mask.tolist() == [[True, True, True], [True, False, False]]
        tokens, mask = pad_token_lists([[1, 2, 3], [4]], pad_token=0, pad_left=True)
        assert tokens.tolist() == [[1, 2, 3], [0, 0, 4]]
        assert mask.tolist() == [[True, True, True], [False, False, True]]


class TestGenerateCandidates:
    def test_batch_is_the_same_as_single_greedy_search(self, decoder):
        candidates = generate_candidates(
            decoder, INPUTS, TOKEN_SLICE, EOS, beam_size=1, max_len=12
        )
        for tokens, candidate in zip(INPUTS, candidates):
            assert candidate == [greedy_search(decoder, tokens, max_len=12)]

    def test_beam_search_is_the_same_as_exhaustive_search(self, decoder):
        # there are only two tokens besides EOS, so all the possible outputs can be enumerated
        token_slice = (EOS - 2, EOS + 1)
        beams = generate_candidates(
            decoder, INPUTS, token_slice, EOS, beam_size=3, max_len=2
        )
        outputs = [[i, j] for i in range(EOS - 2, EOS) for j in range(EOS - 2, EOS + 1)]
        for tokens, candidates in zip(INPUTS, beams):
            scores = score_targets(
                decoder, [tokens] * len(outputs), outputs, token_slice
            )
            order = sorted(range(len(outputs)), key=lambda i: -scores[i])
            expected = [[t for t in outputs[i] if t != EOS] for i in order[:3]]
            assert candidates == expected

    def test_random_sampling(self, decoder):
        torch.manual_seed(0)
        candidates = generate_candidates(
            decoder,
            INPUTS,
            TOKEN_SLICE,
            EOS,
            beam_size=2,
            sample_num=6,
            temperature=1.5,
            top_k=10,
            top_p=0.95,
            max_len=8,
            forbid_repeat=True,
        )
        for cands in candidates:
            assert 2 < len(cands) <= 8
            assert len(set(map(tuple, cands))) == len(cands)
            for cand in cands:
                assert all(TOKEN_SLICE[0] <= token < EOS for token in cand)
                assert all(a != b for a, b in zip(cand[:-1], cand[1:]))

    def test_unfinished_candidates(self, decoder, monkeypatch):
        """They are only returned if there is no finished one."""
        a, b = TOKEN_SLICE[0], TOKEN_SLICE[0] + 1
        results = [[a, b, a], [a, EOS, EOS], [b, a, b], [a, a, a]]

        def generate(input_ids, **kwargs):
            return torch.cat(
                [input_ids.repeat_interleave(2, 0), torch.tensor(results)], 1
            )

        monkeypatch.setattr(decoder.lm, "generate", generate)
        with pytest.warns(UserWarning, match="1 inputs are truncated to 3"):
            candidates = generate_candidates(
                decoder, INPUTS[:2], TOKEN_SLICE, EOS, beam_size=2, max_len=3
            )
        assert candidates == [[[a]], [[b, a, b], [a, a, a]]]

    def test_no_candidate(self, decoder):
        with pytest.raises(AssertionError):
            generate_candidates(decoder, INPUTS, TOKEN_SLICE, EOS, beam_size=0)


class TestTokenSliceLogitsProcessor:
    def test_forbidden_tokens(self):
        processor = TokenSliceLogitsProcessor((2, 5), forbid_repeat=True)
        # the scores out of the slice have no influence on the others
        logits = torch.tensor([[9.0, 9.0, 0.0, 0.0, 0.0, 9.0]] * 2)
        scores = processor(torch.tensor([[0, 3], [3, 0]]), logits)
        assert scores[1, 2:5].exp().tolist() == pytest.approx([1 / 3] * 3)
        assert scores.isfinite().tolist() == [
            [False, False, True, False, True, False],
            [False, False, True, True, True, False],
        ]


class TestScoreTargets:
    def test_same_as_manual_calculation(self, decoder):
        targets = [[331, 332, EOS], [340, EOS], [335, 336, 337, 338, EOS]]
        expected = []
        for tokens, target in zip(INPUTS, targets):
            with torch.no_grad():
                hidden = decoder(torch.tensor([tokens + target]))
            log_probs = decoder.predict(hidden[0], TOKEN_SLICE).log_softmax(dim=-1)
            expected.append(
                sum(
                    log_probs[len(tokens) + i - 1, token - TOKEN_SLICE[0]].item()
                    for i, token in enumerate(target)
                )
                / len(target)
            )
        for batch_tokens in [1, 14, 1000]:
            scores = score_targets(decoder, INPUTS, targets, TOKEN_SLICE, batch_tokens)
            assert scores == pytest.approx(expected, abs=1e-4)
