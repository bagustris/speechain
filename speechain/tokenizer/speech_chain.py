from typing import List, Union

import torch

from speechain.tokenizer.abs import Tokenizer
from speechain.tokenizer.g2p import (
    build_g2p,
    cmu_phn_list,
    expand_numbers,
    text2phn,
)
from speechain.utilbox.dump_util import en_text_process


class SpeechChainTokenizer(Tokenizer):
    """The unified tokenizer of text, phonemes, and discrete speech units for LLM-based
    speech chain models.

    The vocabulary of a pretrained LLM is extended by the following tokens:

    | Token index                                   | Token                                   |
    |-----------------------------------------------|-----------------------------------------|
    | [0, text_vocab_size)                          | tokens of the pretrained LLM            |
    | text_vocab_size                               | `<eos_text>`                            |
    | text_vocab_size + 1                           | `<bos_text>`                            |
    | [phn_start, phn_start + len(phn_list))        | phonemes and punctuation marks          |
    | [unit_start, unit_start + unit_num)           | discrete speech units                   |
    | unit_start + unit_num                         | `<eos_unit>`                            |
    | the last two ones                             | `<bos_unit>` and `<bos_phn>`            |

    All the new tokens are placed after the original vocabulary, so none of them shares its embedding vector with a
    text token of the LLM. Besides, the tokens that can be predicted in each task are contiguous, so both of the loss
    calculation and decoding only need to consider a slice of the vocabulary (`tts_slice` and `asr_slice`).

    A training sequence is made up of several segments. Each segment starts with the <bos> token of its modality:
        TTS: <bos_text> text <bos_phn> phonemes <bos_unit> | units <eos_unit>
        ASR: <bos_unit> units <bos_text> | text <eos_text>
    where the model learns to predict the tokens after '|'.
    """

    # the punctuation marks below are the only ones retained by g2p_en
    phn_list = cmu_phn_list + ["<space>", ",", ".", "?", "!", "'", "-", "<unk_phn>"]

    def __init__(
        self,
        text_tokenizer,
        text_vocab_size: int,
        unit_num: int = 1000,
        tts_text: bool = True,
        tts_phn: bool = True,
    ):
        """
        The vocabulary comes from the pretrained LLM rather than a 'vocab' file on the disk, so the initialization
        function of the base class is not used here.

        Args:
            text_tokenizer:
                The HuggingFace tokenizer of the pretrained LLM.
            text_vocab_size: int
                The number of the embedding vectors in the pretrained LLM. It may be larger than the number of the tokens
                in `text_tokenizer`.
            unit_num: int = 1000
                The number of discrete speech units.
            tts_text: bool = True
                Whether to give the text to the model as the input of TTS.
            tts_phn: bool = True
                Whether to give the phonemes to the model as the input of TTS.
        """
        assert tts_text or tts_phn, "tts_text and tts_phn cannot be False together!"
        self.text_tokenizer = text_tokenizer
        self.unit_num = unit_num
        self.tts_text, self.tts_phn = tts_text, tts_phn

        self.eos_text = text_vocab_size
        self.bos_text = text_vocab_size + 1
        self.phn_start = text_vocab_size + 2
        self.phn2idx = {phn: self.phn_start + i for i, phn in enumerate(self.phn_list)}
        self.unk_phn = self.phn2idx["<unk_phn>"]
        self.unit_start = self.phn_start + len(self.phn_list)
        self.eos_unit = self.unit_start + unit_num
        self.bos_unit = self.eos_unit + 1
        self.bos_phn = self.eos_unit + 2
        self.vocab_size = self.eos_unit + 3

        # the first and last tokens that can be predicted in each task
        self.tts_slice = (self.unit_start, self.eos_unit + 1)
        self.asr_slice = (0, self.eos_text + 1)

        # any token can be used for padding because the padded positions are neither attended to nor evaluated
        self.ignore_idx = self.eos_text

    # --- Conversion between Raw Data and Token Indices --- #
    def text2phn(self, text: str) -> List[str]:
        """Convert a sentence in the natural format into phonemes.

        The results are the same as the phonemes dumped by speechain/datasets/pyscripts/vocab_generator.py.
        """
        # the converter is lazily initialized because it is not needed if the phonemes have been dumped
        if not hasattr(self, "g2p"):
            self.g2p = build_g2p()
        # the numbers need to be spelled out here because they are removed by en_text_process()
        text = expand_numbers(text)
        if not any(char.isalpha() for char in text):
            return []
        return text2phn(en_text_process(text, txt_format="punc"), self.g2p)

    def encode_text(self, text: str) -> List[int]:
        return self.text_tokenizer(text, add_special_tokens=False)["input_ids"]

    def encode_phn(self, phn: List[str]) -> List[int]:
        return [self.phn2idx.get(p, self.unk_phn) for p in phn]

    def encode_unit(self, unit: List[int]) -> List[int]:
        assert (
            0 <= min(unit) and max(unit) < self.unit_num
        ), f"The speech units must be in [0, {self.unit_num}), but got [{min(unit)}, {max(unit)}]!"
        return [self.unit_start + u for u in unit]

    def decode_text(self, tokens: List[int]) -> str:
        text = self.text_tokenizer.decode(
            [token for token in tokens if token < self.eos_text],
            skip_special_tokens=True,
        )
        return " ".join(text.split())

    def decode_unit(self, tokens: List[int]) -> List[int]:
        return [
            token - self.unit_start
            for token in tokens
            if self.unit_start <= token < self.eos_unit
        ]

    # --- Input and Target Sequences of Each Task --- #
    def tts_input(self, text: str, phn: List[str]) -> List[int]:
        tokens = []
        if self.tts_text:
            tokens += [self.bos_text] + self.encode_text(text)
        if self.tts_phn:
            tokens += [self.bos_phn] + self.encode_phn(phn)
        return tokens + [self.bos_unit]

    def tts_target(self, unit: List[int]) -> List[int]:
        return self.encode_unit(unit) + [self.eos_unit]

    def asr_input(self, unit: List[int]) -> List[int]:
        return [self.bos_unit] + self.encode_unit(unit) + [self.bos_text]

    def asr_target(self, text: str) -> List[int]:
        return self.encode_text(text) + [self.eos_text]

    # --- Interfaces of the Base Class --- #
    def text2tensor(
        self,
        text: str,
        no_sos: bool = False,
        no_eos: bool = False,
        return_tensor: bool = True,
    ) -> Union[torch.LongTensor, List[int]]:
        tokens = self.encode_text(text)
        if not no_sos:
            tokens = [self.bos_text] + tokens
        if not no_eos:
            tokens = tokens + [self.eos_text]
        return torch.LongTensor(tokens) if return_tensor else tokens

    def tensor2text(self, tensor: Union[torch.LongTensor, List[int]]) -> str:
        return self.decode_text(
            tensor.tolist() if hasattr(tensor, "tolist") else tensor
        )
