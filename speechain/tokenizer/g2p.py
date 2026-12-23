import re
from typing import List

import nltk
import torch
from g2p_en import G2p
from g2p_en.expand import normalize_numbers

from speechain.tokenizer.abs import Tokenizer

# some abnormal phonemes G2P may give during decoding
abnormal_phns = [
    "...",
    ". ...",
    "... .",
    ". .",
    ". . .",
    ". . . .",
    ". . . . . . .",
    ". . . . . .",
    ". . . . . . . .",
    ". . . . .",
    ". . . . . . . . .",
    "..",
    ".. ..",
]
cmu_phn_list = [
    "AH",
    "AH0",
    "AH1",
    "AH2",
    "IH",
    "IH0",
    "IH1",
    "IH2",
    "EH",
    "EH0",
    "EH1",
    "EH2",
    "AE",
    "AE0",
    "AE1",
    "AE2",
    "ER",
    "ER0",
    "ER1",
    "ER2",
    "UW",
    "UW0",
    "UW1",
    "UW2",
    "IY",
    "IY0",
    "IY1",
    "IY2",
    "AA",
    "AA0",
    "AA1",
    "AA2",
    "AY",
    "AY0",
    "AY1",
    "AY2",
    "AO",
    "AO0",
    "AO1",
    "AO2",
    "EY",
    "EY0",
    "EY1",
    "EY2",
    "OW",
    "OW0",
    "OW1",
    "OW2",
    "AW",
    "AW0",
    "AW1",
    "AW2",
    "UH",
    "UH0",
    "UH1",
    "UH2",
    "OY",
    "OY0",
    "OY1",
    "OY2",
    "T",
    "N",
    "D",
    "S",
    "R",
    "L",
    "DH",
    "M",
    "K",
    "Z",
    "W",
    "HH",
    "P",
    "V",
    "F",
    "B",
    "NG",
    "G",
    "SH",
    "Y",
    "CH",
    "TH",
    "JH",
    "ZH",
]


def build_g2p() -> G2p:
    """Build the grapheme-to-phoneme converter.

    g2p_en only downloads the part-of-speech tagger for NLTK 3.8 and earlier versions, so the one used by the later
    versions is downloaded here.
    """
    try:
        nltk.data.find("taggers/averaged_perceptron_tagger_eng")
    except LookupError:
        nltk.download("averaged_perceptron_tagger_eng")
    return G2p()


def expand_numbers(text: str) -> str:
    """Spell out the numbers in a sentence, e.g., '1999' -> 'nineteen ninety-nine'.

    The numbers with 20 or more characters are read digit by digit. They seldom appear in real text but may be generated
    by ASR models, and g2p_en crashes if a number is too long to have a name in English.
    """
    text = re.sub(
        r"[0-9][0-9,]{18,}[0-9]", lambda m: " ".join(re.findall("[0-9]", m[0])), text
    )
    return normalize_numbers(text)


def text2phn(text: str, g2p: G2p, stress: bool = True) -> List[str]:
    """Convert a sentence into the phoneme list used by the whole toolkit.

    Both the dumped phonemes for training and the on-the-fly phonemes for inference come from this function, so
    they always share the same format.

    Args:
        text: str
            The sentence to be converted.
        g2p: G2p
            The grapheme-to-phoneme converter.
        stress: bool = True
            Whether to retain the stress marks of the vowels, e.g., 'AH0'.

    Returns: List[str]
        The phoneme list where the words are separated by '<space>'.
    """
    phn_list = []
    for phn in g2p(expand_numbers(text)):
        if phn in abnormal_phns:
            continue
        elif phn == " ":
            phn_list.append("<space>")
        elif phn not in cmu_phn_list:
            # punctuation marks take the place of the blank before them
            if phn_list and phn_list[-1] == "<space>":
                phn_list[-1] = phn
            else:
                phn_list.append(phn)
        elif not stress and phn[-1].isdigit():
            phn_list.append(phn[:-1])
        else:
            phn_list.append(phn)
    return phn_list


class GraphemeToPhonemeTokenizer(Tokenizer):
    """Tokenizer implementation that converts the input sentence string into phoneme
    tokens by the g2p package.

    References: https://github.com/Kyubyong/g2p
    """

    def text2tensor(
        self,
        text: str or List[str],
        no_sos: bool = False,
        no_eos: bool = False,
        return_tensor: bool = True,
    ):
        """
        This text-to-tensor function can take two types of input:
        1. raw string of the transcript sentence
        2. structured string of the phonemes dumped in advance

        But we recommend you to feed the type no.2 to this function because if the input it type no.1, the raw string
        needs to be decoded by g2p_en.G2p in each epoch, which not only consumes a lot of CPU but also slow down the
        model forward.

        """
        # initialize the tensor as an empty list
        tokens = []
        # whether to attach sos at the beginning of the tokens
        if not no_sos:
            tokens.append(self.sos_eos_idx)

        # when input text is a raw string, turn it into the same format as the dumped phoneme lists
        if not isinstance(text, List):
            # initialize g2p convertor lazily during training
            if not hasattr(self, "g2p"):
                self.g2p = build_g2p()
            text = text2phn(text, self.g2p)
        tokens += [self.token2idx.get(phn, self.unk_idx) for phn in text]

        # whether to attach eos at the end of the tokens
        if not no_eos:
            tokens.append(self.sos_eos_idx)

        if return_tensor:
            return torch.LongTensor(tokens)
        else:
            return tokens
