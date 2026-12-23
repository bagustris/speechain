import argparse
import os
import sys
from typing import Dict, List

import editdistance
import numpy as np
import torch
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor

# Add SPEECHAIN_ROOT to the path so that this script can be executed directly
# even when the speechain package is not installed into the current environment
_SPEECHAIN_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if _SPEECHAIN_ROOT not in sys.path:
    sys.path.insert(0, _SPEECHAIN_ROOT)

from speechain.utilbox.audio_util import get_cached_resampler
from speechain.utilbox.data_loading_util import (
    load_idx2data_file,
    parse_path_args,
    read_data_by_path,
)
from speechain.utilbox.hub_util import split_revision

WHISPER_SAMPLE_RATE = 16000


def parse():
    parser = argparse.ArgumentParser(
        description="Calculate the corpus-level WER and CER of either ASR hypotheses or synthetic waveforms. "
        "The waveforms are first transcribed by Whisper. Both references and hypotheses are normalized by the text "
        "normalizer of Whisper."
    )
    parser.add_argument(
        "--idx2ref",
        type=str,
        required=True,
        help="The path of the 'idx2text' file of the reference transcripts.",
    )
    parser.add_argument(
        "--idx2hypo",
        type=str,
        default=None,
        help="The path of the 'idx2text' file of the ASR hypotheses.",
    )
    parser.add_argument(
        "--idx2wav",
        type=str,
        default=None,
        help="The path of the 'idx2wav' file of the synthetic waveforms.",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default=None,
        help="The path where the results are saved. If not given, they will be saved to the folder of your hypotheses "
        "or waveforms. (default: None)",
    )
    parser.add_argument(
        "--whisper_model",
        type=str,
        default="openai/whisper-large-v2@ae4642769ce2ad8fc292556ccea8e901f1530655",
        help="The Whisper model on the HuggingFace Hub used for transcription. Its name may be followed by '@' and a "
        "commit hash. (default: openai/whisper-large-v2 whose version is fixed)",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="en",
        help="The language of the references. (default: en)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="The number of the waveforms transcribed at the same time. (default: 16)",
    )
    return parser.parse_args()


@torch.inference_mode()
def transcribe(
    idx2wav: Dict[str, str],
    processor: WhisperProcessor,
    whisper_model: str,
    language: str,
    batch_size: int,
) -> Dict[str, str]:
    """Transcribe the waveforms by Whisper with greedy decoding."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    source, revision = split_revision(whisper_model)
    model = WhisperForConditionalGeneration.from_pretrained(
        source, revision=revision, dtype=dtype
    )
    model.eval().to(device)

    indices, idx2hypo, resamplers = list(idx2wav.keys()), dict(), dict()
    for i in tqdm(range(0, len(indices), batch_size)):
        batch, wavs = indices[i : i + batch_size], []
        for idx in batch:
            wav, sample_rate = read_data_by_path(idx2wav[idx], return_sample_rate=True)
            wav = torch.as_tensor(np.asarray(wav), dtype=torch.float32).squeeze(-1)
            if sample_rate != WHISPER_SAMPLE_RATE:
                wav = get_cached_resampler(
                    resamplers, sample_rate, WHISPER_SAMPLE_RATE
                )(wav)
            wavs.append(wav.numpy())
        # Whisper receives 30 seconds at a time, and the rest of a waveform is cut off by default. The longer ones must be
        # given in full with an attention mask so that they are transcribed segment by segment. If there is any, the
        # batch is processed one by one because padding all of it to the longest one may exhaust the GPU memory.
        max_len, hypos = processor.feature_extractor.n_samples, []
        has_long_wav = max(map(len, wavs)) > max_len
        for group in [[wav] for wav in wavs] if has_long_wav else [wavs]:
            long_conf = dict()
            if len(group[0]) > max_len:
                long_conf = dict(
                    truncation=False, padding="longest", return_attention_mask=True
                )
            inputs = processor(
                group,
                sampling_rate=WHISPER_SAMPLE_RATE,
                return_tensors="pt",
                **long_conf,
            )
            mask = inputs.attention_mask.to(device) if len(long_conf) > 0 else None
            tokens = model.generate(
                inputs.input_features.to(device=device, dtype=dtype),
                attention_mask=mask,
                language=language,
                task="transcribe",
                return_timestamps=True,
                do_sample=False,
                num_beams=1,
            )
            hypos += processor.batch_decode(tokens, skip_special_tokens=True)
        idx2hypo.update(zip(batch, [hypo.strip() for hypo in hypos]))
    return idx2hypo


def get_error_rate(refs: List, hypos: List, sample_num: int = 1000) -> Dict[str, float]:
    """Calculate the corpus-level error rate and its 95% confidence interval by
    bootstrapping the utterances."""
    errors = np.array([editdistance.eval(r, h) for r, h in zip(refs, hypos)])
    lengths = np.array([len(r) for r in refs])
    samples = np.random.default_rng(0).integers(len(refs), size=(sample_num, len(refs)))
    low, high = np.percentile(
        errors[samples].sum(axis=1) / lengths[samples].sum(axis=1), [2.5, 97.5]
    )
    return dict(value=errors.sum() / lengths.sum(), low=low, high=high)


def main(
    idx2ref: str,
    idx2hypo: str,
    idx2wav: str,
    save_path: str,
    whisper_model: str,
    language: str,
    batch_size: int,
):
    assert (idx2hypo is None) != (
        idx2wav is None
    ), "Please give either --idx2hypo for ASR or --idx2wav for TTS!"
    hypo_path = parse_path_args(idx2wav if idx2hypo is None else idx2hypo)
    save_path = (
        os.path.dirname(hypo_path) if save_path is None else parse_path_args(save_path)
    )
    os.makedirs(save_path, exist_ok=True)

    # all the hypotheses must have their references while the references may be more
    refs, hypos = load_idx2data_file(parse_path_args(idx2ref)), dict()
    source, revision = split_revision(whisper_model)
    processor = WhisperProcessor.from_pretrained(source, revision=revision)
    if idx2hypo is not None:
        # the lines of the empty hypotheses only have the indices
        with open(hypo_path, encoding="utf-8") as f:
            for line in f:
                idx, _, hypo = line.rstrip("\n").partition(" ")
                hypos[idx] = hypo
    else:
        hypos = transcribe(
            idx2wav=load_idx2data_file(hypo_path),
            processor=processor,
            whisper_model=whisper_model,
            language=language,
            batch_size=batch_size,
        )
        np.savetxt(
            os.path.join(save_path, "idx2whisper_text"),
            list(hypos.items()),
            fmt="%s",
            encoding="utf-8",
        )

    # text normalization
    tokenizer = processor.tokenizer
    normalize = tokenizer.normalize if language == "en" else tokenizer.basic_normalize
    pairs = [(normalize(refs[idx]), normalize(hypos[idx])) for idx in hypos.keys()]
    pairs = [(ref.strip(), hypo.strip()) for ref, hypo in pairs if ref.strip() != ""]
    norm_refs, norm_hypos = zip(*pairs)

    # evaluation report
    wer = get_error_rate(
        [r.split() for r in norm_refs], [h.split() for h in norm_hypos]
    )
    cer = get_error_rate(norm_refs, norm_hypos)
    report = [
        "# Corpus-level Evaluation:",
        f"* **utterance number:** {len(norm_refs)}",
        f"* **word number:** {sum(len(r.split()) for r in norm_refs)}",
    ]
    for name, rate in dict(wer=wer, cer=cer).items():
        report.append(
            f"* **{name}:** {rate['value']:.2%} "
            f"(95% confidence interval: {rate['low']:.2%} - {rate['high']:.2%})"
        )
    report = "\n".join(report)
    print(report)
    with open(os.path.join(save_path, "corpus_results.md"), "w", encoding="utf-8") as f:
        f.write(report + "\n")


if __name__ == "__main__":
    main(**vars(parse()))
