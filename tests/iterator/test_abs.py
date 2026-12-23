import inspect

import pytest

torch = pytest.importorskip("torch")


class TestIteratorAbsImport:
    def test_import(self):
        from speechain.iterator.abs import Iterator

        assert Iterator is not None

    def test_is_class(self):
        from speechain.iterator.abs import Iterator

        assert inspect.isclass(Iterator)


class TestBuildLoader:
    @pytest.fixture
    def build(self, tmp_path):
        """Build an iterator of 10 sentences sorted by their lengths."""
        from speechain.iterator.abs import Iterator

        path = str(tmp_path / "idx2text")
        with open(path, "w") as f:
            f.writelines(f"utt{i} {'a' * (i + 1)}\n" for i in range(10))

        def _build(**kwargs):
            return Iterator(
                dataset_type="unit_text.UnitTextDataset",
                dataset_conf=dict(main_data=dict(text=path)),
                num_workers=0,
                **kwargs,
            )

        return _build

    @staticmethod
    def get_epoch(iterator, epoch):
        return [batch["text"][0] for batch in iterator.build_loader(epoch)]

    def test_all_the_batches(self, build):
        iterator = build(shuffle=False)
        assert self.get_epoch(iterator, 1) == ["a" * i for i in range(10, 0, -1)]
        assert self.get_epoch(iterator, 2) == self.get_epoch(iterator, 1)

    def test_resuming_has_the_same_order(self, build):
        """The order of an epoch doesn't depend on the previous epochs."""
        iterator = build(shuffle=True, seed=3)
        epochs = [self.get_epoch(iterator, epoch) for epoch in [1, 2, 3]]
        assert epochs[0] != epochs[1] and sorted(epochs[0]) == sorted(epochs[1])
        assert self.get_epoch(build(shuffle=True, seed=3), 3) == epochs[2]

    @pytest.mark.parametrize("shuffle", [True, False])
    @pytest.mark.parametrize("batches_per_epoch", [4, 25])
    def test_clips_go_through_all_the_data(self, build, shuffle, batches_per_epoch):
        iterator = build(shuffle=shuffle, batches_per_epoch=batches_per_epoch)
        epochs = [self.get_epoch(iterator, epoch) for epoch in range(1, 6)]
        assert [len(epoch) for epoch in epochs] == [batches_per_epoch] * 5
        texts = sum(epochs, [])
        # all the data instances are equally used
        counts = [texts.count("a" * i) for i in range(1, 11)]
        assert min(counts) > 0 and max(counts) - min(counts) <= 1

    def test_random_clips_have_various_lengths(self, build):
        iterator = build(shuffle=True, batches_per_epoch=4)
        lens = [len(text) for text in self.get_epoch(iterator, 1)]
        # the clip of the sorted batches only has the longest sentences
        assert min(lens) < 7

    @pytest.mark.parametrize("batches_per_epoch", [None, 4, 25])
    @pytest.mark.parametrize("start_step", [0, 3])
    def test_indices_match_the_loaded_batches(
        self, build, batches_per_epoch, start_step
    ):
        """The testing results are saved by the indices in the same positions."""
        iterator = build(shuffle=True, batches_per_epoch=batches_per_epoch)
        for epoch in [1, 2]:
            texts = [b["text"][0] for b in iterator.build_loader(epoch, start_step)]
            indices = iterator.get_batch_indices(epoch)
            assert len(indices) == (batches_per_epoch or 10)
            # 'utt{i}' has i + 1 letters
            assert [f"utt{len(text) - 1}" for text in texts] == [
                index for index, in indices[start_step:]
            ]
