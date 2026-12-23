"""
Generate the metadata of LJSpeech for the LLM-based speech chain (recipes/unified_speechain/ljspeech).

Different from meta_generator.py which splits LJSpeech by its sections, the utterances are randomly divided into the
training, validation, and test sets here. The training set is further divided into several parts, so you can treat some
of them as labeled data and the others as unlabeled data by `data_selection` in your data configuration.
"""
import argparse
import os
import random
import sys
from typing import Dict

# Add SPEECHAIN_ROOT to the path so that the speechain package can be imported
# even when the toolkit is not installed into the current environment
speechain_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if speechain_root not in sys.path:
    sys.path.insert(0, speechain_root)


from speechain.datasets.meta_generator import SpeechTextMetaGenerator
from speechain.tokenizer.g2p import build_g2p, text2phn
from speechain.utilbox.dump_util import en_text_process


class LJSpeechChainMetaGenerator(SpeechTextMetaGenerator):
    """
    The metadata files generated for each subset are:
        1. idx2wav: the paths of the waveforms
        2. idx2raw_text: the transcripts in the natural format
        3. idx2phn: the phoneme lists of the transcripts
        4. idx2part (training set only): the part that each utterance belongs to, i.e., 'part1', 'part2', ...
    """

    @staticmethod
    def add_parse(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
        parser.set_defaults(txt_format="raw")
        group = parser.add_argument_group("Specific Arguments for the Speech Chain.")
        group.add_argument("--seed", type=int, default=42,
                           help="The random seed used to divide the utterances. (default: 42)")
        group.add_argument("--valid_ratio", type=float, default=0.1,
                           help="The ratio of the utterances used for validation. (default: 0.1)")
        group.add_argument("--test_ratio", type=float, default=0.1,
                           help="The ratio of the utterances used for test. (default: 0.1)")
        group.add_argument("--part_num", type=int, default=4,
                           help="The number of the parts that the training set is divided into. (default: 4)")
        return parser

    def generate_meta_dict(self, src_path: str, txt_format: str, seed: int = 42, valid_ratio: float = 0.1,
                           test_ratio: float = 0.1, part_num: int = 4) -> Dict[str, Dict[str, Dict[str, str]]]:
        # --- 1. Transcript Reading --- #
        idx2text = dict()
        with open(os.path.join(src_path, "metadata.csv"), encoding="utf-8") as f:
            for line in f:
                idx, _, text = line.rstrip("\n").split("|")
                for quote, new_quote in {"“": '"', "”": '"', "’": "'"}.items():
                    text = text.replace(quote, new_quote)
                idx2text[idx] = text

        # --- 2. Data Division --- #
        indices = sorted(idx2text.keys())
        random.Random(seed).shuffle(indices)
        valid_num, test_num = round(len(indices) * valid_ratio), round(len(indices) * test_ratio)
        train_num = len(indices) - valid_num - test_num
        subsets = dict(train=indices[:train_num],
                       valid=indices[train_num: train_num + valid_num],
                       test=indices[train_num + valid_num:])

        # --- 3. Metadata Generation --- #
        g2p, meta_dict = build_g2p(), dict()
        for subset, subset_indices in subsets.items():
            subset_indices = sorted(subset_indices)
            meta_dict[subset] = {
                "idx2wav": {idx: os.path.join(src_path, "wavs", f"{idx}.wav") for idx in subset_indices},
                f"idx2{txt_format}_text": {idx: en_text_process(idx2text[idx], txt_format) for idx in subset_indices},
                "idx2phn": {idx: str(text2phn(en_text_process(idx2text[idx], "punc"), g2p)) for idx in subset_indices},
            }
        meta_dict["train"]["idx2part"] = dict(sorted(
            (idx, f"part{i * part_num // train_num + 1}") for i, idx in enumerate(subsets["train"])
        ))
        return meta_dict


if __name__ == "__main__":
    LJSpeechChainMetaGenerator().main()
