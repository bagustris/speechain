import argparse
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

# Add SPEECHAIN_ROOT to the path so that this script can be executed directly
# even when the speechain package is not installed into the current environment
_SPEECHAIN_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
if _SPEECHAIN_ROOT not in sys.path:
    sys.path.insert(0, _SPEECHAIN_ROOT)

from speechain.module.frontend.speech2unit import Speech2Unit
from speechain.utilbox.audio_util import get_cached_resampler
from speechain.utilbox.data_loading_util import (
    load_idx2data_file,
    parse_path_args,
    read_data_by_path,
)
from speechain.utilbox.type_util import str2dict


def parse():
    parser = argparse.ArgumentParser(description="params")
    parser.add_argument(
        "--idx2wav",
        type=str,
        required=True,
        help="The path of the 'idx2wav' file of the waveforms whose units you want to extract.",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default=None,
        help="The path where the file 'idx2unit' is saved. If not given, it will be saved to the folder of "
        "'idx2wav'. (default: None)",
    )
    parser.add_argument(
        "--extractor_conf",
        type=str2dict,
        default=dict(),
        help="The arguments of speechain.module.frontend.speech2unit.Speech2Unit given in the format of "
        "'key1:value1,key2:value2'. If not given, the units of multilingual HuBERT will be extracted.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="The device used for extraction. (default: the first GPU if available)",
    )
    return parser.parse_args()


def main(idx2wav: str, save_path: str, extractor_conf: dict, device: str):
    idx2wav = parse_path_args(idx2wav)
    save_path = (
        os.path.dirname(idx2wav) if save_path is None else parse_path_args(save_path)
    )
    os.makedirs(save_path, exist_ok=True)
    idx2unit_path = os.path.join(save_path, "idx2unit")
    if os.path.exists(idx2unit_path):
        print(f"{idx2unit_path} has already existed, so the extraction is skipped.")
        return

    extractor = Speech2Unit(**extractor_conf).to(device)
    idx2unit, resamplers = dict(), dict()
    for idx, wav_path in tqdm(load_idx2data_file(idx2wav).items()):
        # wav: (sample_num, 1)
        wav, sample_rate = read_data_by_path(wav_path, return_sample_rate=True)
        wav = torch.as_tensor(np.asarray(wav), dtype=torch.float32, device=device)
        if sample_rate != extractor.sample_rate:
            resampler = get_cached_resampler(
                resamplers, sample_rate, extractor.sample_rate, device=device
            )
            wav = resampler(wav.squeeze(-1)).unsqueeze(-1)
        units = extractor(wav.unsqueeze(0), torch.tensor([wav.size(0)]))[0]
        idx2unit[idx] = " ".join(map(str, units))

    np.savetxt(idx2unit_path, list(idx2unit.items()), fmt="%s")
    print(f"The units of {len(idx2unit)} waveforms have been saved to {idx2unit_path}.")


if __name__ == "__main__":
    main(**vars(parse()))
