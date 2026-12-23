import argparse
import heapq
import os
import re
import sys
from collections import Counter
from typing import Dict, List

import numpy as np

# Add SPEECHAIN_ROOT to the path so that this script can be executed directly
# even when the speechain package is not installed into the current environment
_SPEECHAIN_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
if _SPEECHAIN_ROOT not in sys.path:
    sys.path.insert(0, _SPEECHAIN_ROOT)

from speechain.utilbox.data_loading_util import load_idx2data_file, parse_path_args


def parse():
    parser = argparse.ArgumentParser(
        description="Select the sentences from a text corpus to train a speech chain with unlabeled text. The words that "
        "seldom appear in the labeled data are preferred because they are the ones that ASR models cannot recognize."
    )
    parser.add_argument(
        "--idx2text",
        type=str,
        nargs="+",
        required=True,
        help="The paths of the 'idx2text' files of the text corpus.",
    )
    parser.add_argument(
        "--idx2labeled_text",
        type=str,
        required=True,
        help="The path of the 'idx2text' file of your labeled training data.",
    )
    parser.add_argument(
        "--idx2held_out_text",
        type=str,
        nargs="+",
        required=True,
        help="The paths of the 'idx2text' files of your validation and test data. The sentences that overlap with them "
        "are never selected.",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        required=True,
        help="The path where the 'idx2raw_text' file of the selected sentences is saved.",
    )
    parser.add_argument(
        "--sentence_num",
        type=int,
        default=30000,
        help="The number of the sentences to be selected. (default: 30000)",
    )
    parser.add_argument(
        "--min_word_num",
        type=int,
        default=5,
        help="The minimal number of the words in a sentence. (default: 5)",
    )
    parser.add_argument(
        "--max_word_num",
        type=int,
        default=35,
        help="The maximal number of the words in a sentence. (default: 35)",
    )
    parser.add_argument(
        "--min_word_count",
        type=int,
        default=3,
        help="The words that appear in the corpus fewer than this number are not taken into account because most of them "
        "are typos or foreign words. (default: 3)",
    )
    parser.add_argument(
        "--overlap_word_num",
        type=int,
        default=6,
        help="The sentences that share this number of consecutive words with the held-out data are regarded as "
        "overlapping ones. The shorter sentences are overlapping if all of their words are included. (default: 6)",
    )
    return parser.parse_args()


def get_words(text: str) -> List[str]:
    return re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text.lower())


def get_ngrams(words: List[str], n: int) -> List[tuple]:
    return [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]


def select_sentences(
    idx2words: Dict[str, List[str]], word_count: Counter, sentence_num: int
) -> List[str]:
    """Greedily select the sentences that improve the word coverage most.

    The gain of adding a word is inversely proportional to how many times it has appeared, and the gain of a sentence is
    averaged over its words. Since the gains never increase during the selection, only the sentence at the top of the
    heap needs to be updated in each step.

    Args:
        idx2words: Dict[str, List[str]]
            The words of each sentence taken into account.
        word_count: Counter
            The number of times that each word appears in the labeled data.
        sentence_num: int
            The number of the sentences to be selected.

    Returns: List[str]
        The indices of the selected sentences.
    """
    word_count = Counter(word_count)

    def get_gain(words: List[str]) -> float:
        return sum(1 / (1 + word_count[w]) for w in set(words)) / max(len(words), 1)

    heap = [(-get_gain(words), idx) for idx, words in idx2words.items()]
    heapq.heapify(heap)
    selected = []
    while len(heap) > 0 and len(selected) < sentence_num:
        _, idx = heap[0]
        gain = get_gain(idx2words[idx])
        # the sentence is still the best one after its gain is updated
        if len(heap) == 1 or gain >= -min(h[0] for h in heap[1:3]):
            heapq.heappop(heap)
            selected.append(idx)
            word_count.update(idx2words[idx])
        else:
            heapq.heapreplace(heap, (-gain, idx))
    return selected


def main(
    idx2text: List[str],
    idx2labeled_text: str,
    idx2held_out_text: List[str],
    save_path: str,
    sentence_num: int,
    min_word_num: int,
    max_word_num: int,
    min_word_count: int,
    overlap_word_num: int,
):
    corpus = dict()
    for path in idx2text:
        corpus.update(load_idx2data_file(parse_path_args(path)))
    labeled_words = [
        get_words(text)
        for text in load_idx2data_file(parse_path_args(idx2labeled_text)).values()
    ]
    held_out_ngrams = {
        ngram
        for path in idx2held_out_text
        for text in load_idx2data_file(parse_path_args(path)).values()
        # the sentences shorter than overlap_word_num are compared by all of their words
        for n in range(min(min_word_num, overlap_word_num), overlap_word_num + 1)
        for ngram in get_ngrams(get_words(text), n)
    }

    # remove the unsuitable sentences
    idx2words, seen_text, overlap_num = dict(), set(), 0
    for idx, text in corpus.items():
        words = get_words(text)
        if not min_word_num <= len(words) <= max_word_num or text in seen_text:
            continue
        ngrams = get_ngrams(words, min(overlap_word_num, len(words)))
        if not held_out_ngrams.isdisjoint(ngrams):
            overlap_num += 1
            continue
        seen_text.add(text)
        idx2words[idx] = words
    print(
        f"{len(idx2words)} of {len(corpus)} sentences are available. "
        f"{overlap_num} sentences are removed because they overlap with the held-out data."
    )

    corpus_count = Counter(w for words in idx2words.values() for w in words)
    selected = select_sentences(
        idx2words={
            idx: [w for w in words if corpus_count[w] >= min_word_count]
            for idx, words in idx2words.items()
        },
        word_count=Counter(w for words in labeled_words for w in words),
        sentence_num=sentence_num,
    )

    save_path = parse_path_args(save_path)
    os.makedirs(save_path, exist_ok=True)
    np.savetxt(
        os.path.join(save_path, "idx2raw_text"),
        [(idx, corpus[idx]) for idx in sorted(selected)],
        fmt="%s",
        encoding="utf-8",
    )
    print(f"{len(selected)} sentences have been saved to {save_path}/idx2raw_text.")


if __name__ == "__main__":
    main(**vars(parse()))
