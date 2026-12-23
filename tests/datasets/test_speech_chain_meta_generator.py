"""The metadata generator of recipes/unified_speechain/ljspeech, which is placed out of the speechain package."""

import os
import subprocess
import sys

import pytest

from speechain.utilbox.data_loading_util import load_idx2data_file

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = f"{ROOT}/data/ljspeech/speech_chain_meta_generator.py"
UTTERANCE_NUM = 40


@pytest.fixture(scope="module")
def meta_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("ljspeech")
    with open(path / "metadata.csv", "w", encoding="utf-8") as f:
        for i in range(UTTERANCE_NUM):
            f.write(f"LJ{i:03d}|In 1999|“It’s  number nineteen, in nineteen.”\n")
    command = [sys.executable, SCRIPT, "--src_path", str(path)]
    command += ["--tgt_path", str(path / "meta")]
    subprocess.run(command, check=True, capture_output=True, cwd=path)
    return path / "meta"


def load(meta_path, subset, name):
    return load_idx2data_file(str(meta_path / subset / name))


def test_subsets_are_disjoint(meta_path):
    indices = [set(load(meta_path, s, "idx2wav")) for s in ["train", "valid", "test"]]
    assert [len(i) for i in indices] == [32, 4, 4]
    assert len(set.union(*indices)) == UTTERANCE_NUM


def test_training_set_is_equally_divided(meta_path):
    parts = list(load(meta_path, "train", "idx2part").values())
    assert {part: parts.count(part) for part in parts} == {
        f"part{i}": 8 for i in range(1, 5)
    }


def test_text_is_natural_and_phonemes_have_punctuation(meta_path):
    texts = load(meta_path, "test", "idx2raw_text")
    assert set(texts.values()) == {'"It\'s number nineteen, in nineteen."'}
    phn = next(iter(load(meta_path, "test", "idx2phn").values()))
    assert phn.startswith("['IH1', 'T', 'S', '<space>'") and phn.endswith("'.']")
