import pytest

pytest.importorskip("torch")

from speechain.datasets.unit_text import UnitTextDataset

UNITS = dict(a="1 1 2 2 2 3", b="4 4 5", c="6 7")
TEXTS = dict(a="Hello, there.", b="Hi!", c="")


@pytest.fixture
def main_data(tmp_path):
    paths = dict()
    for name, data in dict(unit=UNITS, text=TEXTS).items():
        paths[name] = str(tmp_path / f"idx2{name}")
        with open(paths[name], "w") as f:
            f.writelines(f"{key} {value}\n" for key, value in data.items() if value)
    return paths


class TestUnitTextDataset:
    def test_main_data(self, main_data):
        dataset = UnitTextDataset(main_data=main_data)
        # the instances without all the data variables are removed
        assert list(dataset.data_index) == ["a", "b"]
        batch = dataset.collate_fn([dataset["a"], None, dataset["b"]])
        assert batch["unit"] == [[1, 2, 3], [4, 5]]
        assert batch["text"] == ["Hello, there.", "Hi!"]
        assert batch["tasks"] == [["tts", "asr"]] * 2

    def test_phonemes(self, main_data):
        dataset = UnitTextDataset(main_data=main_data, tasks="tts")
        outputs = dataset.extract_main_data_fn(dict(phn="['HH', 'AY1', '<space>']"))
        assert outputs == dict(tasks=["tts"], phn=["HH", "AY1", "<space>"])

    def test_empty_instances_are_skipped(self, main_data):
        dataset = UnitTextDataset(main_data=main_data)
        assert dataset.extract_main_data_fn(dict(unit="", text="Hi!")) is None
        assert dataset.extract_main_data_fn(dict(unit="1 2", text=" ")) is None

    def test_data_len(self):
        data_len = UnitTextDataset.data_len_register_fn(dict(unit=UNITS, text=TEXTS))
        assert data_len == dict(a=3 + 13, b=2 + 3, c=2)

    @pytest.mark.parametrize("tasks", [[], "vc"])
    def test_invalid_tasks(self, main_data, tasks):
        with pytest.raises(AssertionError):
            UnitTextDataset(main_data=main_data, tasks=tasks)
