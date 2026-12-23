import pytest

pytest.importorskip("transformers")

from speechain.tokenizer.speech_chain import SpeechChainTokenizer


@pytest.fixture(scope="module")
def tokenizer(tiny_lm):
    from transformers import AutoTokenizer

    text_tokenizer = AutoTokenizer.from_pretrained(tiny_lm)  # nosec B615
    return SpeechChainTokenizer(text_tokenizer, text_vocab_size=320, unit_num=20)


class TestSpeechChainTokenizer:
    def test_all_the_new_tokens_are_distinct(self, tokenizer):
        new_tokens = [tokenizer.eos_text, tokenizer.bos_text]
        new_tokens += list(tokenizer.phn2idx.values())
        new_tokens += tokenizer.encode_unit(list(range(20)))
        new_tokens += [tokenizer.eos_unit, tokenizer.bos_unit, tokenizer.bos_phn]
        assert new_tokens == list(range(320, tokenizer.vocab_size))

    def test_targets_are_in_the_slices(self, tokenizer):
        start, end = tokenizer.tts_slice
        assert all(start <= token < end for token in tokenizer.tts_target([0, 5, 19]))
        assert end - start == 21
        start, end = tokenizer.asr_slice
        assert all(start <= token < end for token in tokenizer.asr_target("Hello!"))
        assert tokenizer.eos_text == end - 1

    @pytest.mark.parametrize(
        "text", ["Hello, World!", 'Müller\'s "café" in 1999;', "a - b (c) [d]"]
    )
    def test_text_round_trip(self, tokenizer, text):
        assert tokenizer.decode_text(tokenizer.asr_target(text)) == text
        assert tokenizer.tensor2text(tokenizer.text2tensor(text)) == text

    def test_unit_round_trip(self, tokenizer):
        assert tokenizer.decode_unit(tokenizer.tts_target([3, 1, 4])) == [3, 1, 4]

    def test_unit_out_of_range(self, tokenizer):
        with pytest.raises(AssertionError):
            tokenizer.encode_unit([20])

    def test_task_formats(self, tokenizer):
        phn = ["HH", "AY1"]
        text_part = [tokenizer.bos_text] + tokenizer.encode_text("Hi")
        phn_part = [tokenizer.bos_phn] + tokenizer.encode_phn(phn)
        both = tokenizer.tts_input("Hi", phn)
        assert both == text_part + phn_part + [tokenizer.bos_unit]
        unit_part = [tokenizer.bos_unit] + tokenizer.encode_unit([7, 8])
        assert tokenizer.asr_input([7, 8]) == unit_part + [tokenizer.bos_text]

    def test_input_of_tts_can_be_changed(self, tokenizer):
        args = (tokenizer.text_tokenizer, 320, 20)
        text_only = SpeechChainTokenizer(*args, tts_phn=False)
        assert tokenizer.bos_phn not in text_only.tts_input("Hi", ["HH"])
        phn_only = SpeechChainTokenizer(*args, tts_text=False)
        assert tokenizer.bos_text not in phn_only.tts_input("Hi", ["HH"])
        with pytest.raises(AssertionError):
            SpeechChainTokenizer(*args, tts_text=False, tts_phn=False)

    def test_text2phn(self, tokenizer):
        phn = tokenizer.text2phn("Hello, world.")
        assert phn[:5] == ["HH", "AH0", "L", "OW1", ","]
        assert phn[5] == "<space>" and phn[-1] == "."
        assert tokenizer.unk_phn not in tokenizer.encode_phn(phn)
        # the numbers are spelled out instead of being removed
        assert tokenizer.text2phn("In 2 days") == tokenizer.text2phn("In two days")
        assert tokenizer.text2phn("...") == []
        assert tokenizer.encode_phn(["not a phoneme"]) == [tokenizer.unk_phn]
