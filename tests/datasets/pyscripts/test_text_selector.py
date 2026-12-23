import random
import sys
from collections import Counter

import pytest

from speechain.datasets.pyscripts import text_selector


def write(path, texts):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(f"{idx} {text}\n" for idx, text in texts.items())
    return str(path)


class TestTextSelector:
    def test_words(self):
        assert text_selector.get_words('"Don\'t," said Müller-Smith in 1999.') == [
            *["don't", "said"],
            *["müller", "smith", "in"],
        ]

    def test_rare_words_are_preferred(self):
        idx2words = dict(common=["the", "cat"], rare=["the", "lynx"], mixed=["a", "ox"])
        count = Counter(the=100, cat=100, a=100)
        select = text_selector.select_sentences
        assert set(select(idx2words, count, 2)) == {"rare", "mixed"}
        assert len(select(idx2words, count, 10)) == 3
        # the statistics given by the user are not changed
        assert count == Counter(the=100, cat=100, a=100)

    def test_each_selected_sentence_has_the_largest_gain(self):
        random.seed(0)
        words = [f"w{i}" for i in range(40)]
        idx2words = {f"s{i}": random.sample(words, 5) for i in range(60)}
        count = Counter(words[:10])
        selected = text_selector.select_sentences(idx2words, count, 20)
        assert len(set(selected)) == 20
        # replay the selection by calculating the gains of all the remaining sentences in each step
        for idx in selected:
            gains = {
                key: sum(1 / (1 + count[w]) for w in sentence) / 5
                for key, sentence in idx2words.items()
            }
            assert gains[idx] == pytest.approx(max(gains.values()))
            count.update(idx2words.pop(idx))

    def test_command_line(self, tmp_path, monkeypatch):
        corpus = dict(
            good="A lynx was seen near the river.",
            leaked="He said the quick brown fox jumps over it.",
            leaked_short="He never came back again!",
            short="A lynx.",
            same="A lynx was seen near the river.",
        )
        paths = dict(
            idx2text=write(tmp_path / "corpus", corpus),
            idx2labeled_text=write(tmp_path / "train", dict(a="The river was wide.")),
            idx2held_out_text=write(
                tmp_path / "test",
                dict(
                    b="The quick brown fox jumps over the dog.",
                    c="He never came back again.",
                ),
            ),
            save_path=str(tmp_path / "out"),
        )
        argv = [arg for name, path in paths.items() for arg in (f"--{name}", path)]
        monkeypatch.setattr(sys, "argv", ["text_selector.py", *argv])
        text_selector.main(**vars(text_selector.parse()))
        lines = (tmp_path / "out" / "idx2raw_text").read_text().splitlines()
        assert lines == ["good A lynx was seen near the river."]
