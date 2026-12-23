import pytest

torch = pytest.importorskip("torch")


class TestDatasetAbsImport:
    def test_import(self):
        from speechain.datasets.abs import Dataset

        assert Dataset is not None

    def test_is_subclass_of_torch_dataset(self):
        from speechain.datasets.abs import Dataset

        assert issubclass(Dataset, torch.utils.data.Dataset)


class TestDataSelection:
    INDICES = [f"utt{i}" for i in range(10)]

    @pytest.fixture
    def meta_path(self, tmp_path):
        path = str(tmp_path / "idx2part")
        with open(path, "w") as f:
            f.writelines(f"{idx} part{i % 3}\n" for i, idx in enumerate(self.INDICES))
        return path

    def test_group(self, meta_path):
        from speechain.datasets.abs import Dataset

        selected = Dataset.data_selection(
            self.INDICES, "group", ["part0", "part2"], meta_path
        )
        assert selected == [idx for i, idx in enumerate(self.INDICES) if i % 3 != 1]

    def test_random_selection_has_no_duplicate(self):
        from speechain.datasets.abs import Dataset

        for _ in range(20):
            selected = Dataset.data_selection(self.INDICES, "random", -7)
            assert len(selected) == len(set(selected)) == 7
