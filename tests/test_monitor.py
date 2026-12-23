import numpy as np
import pytest

try:
    import torchvision  # noqa: F401
except Exception:
    pytest.skip("torchvision not available or incompatible", allow_module_level=True)

import torch

from speechain.monitor import ValidMonitor


class TestMonitorImport:
    def test_module_importable(self):
        import speechain.monitor as monitor

        assert monitor is not None

    def test_monitor_classes_exist(self):
        from speechain.monitor import Monitor, TestMonitor, TrainValidMonitor

        assert Monitor is not None
        assert TrainValidMonitor is not None
        assert TestMonitor is not None


class TiedModel(torch.nn.Module):
    """The input and output embeddings are tied like most of the language models."""

    def __init__(self, value: float):
        super().__init__()
        self.embedding = torch.nn.Embedding(3, 2)
        self.output = torch.nn.Linear(2, 3, bias=False)
        self.output.weight = self.embedding.weight
        self.norm = torch.nn.BatchNorm1d(2)
        for param in self.parameters():
            torch.nn.init.constant_(param, value)


class TestAverageModel:
    @pytest.fixture
    def monitor(self, tmp_path):
        monitor = ValidMonitor.__new__(ValidMonitor)
        monitor.model_save_path = str(tmp_path)
        monitor.best_model_selection = []
        monitor.last_model_number, monitor.epoch = 3, 3
        return monitor

    def test_tied_parameters_are_averaged_once(self, monitor, tmp_path):
        for epoch in [1, 2, 3]:
            state_dict = TiedModel(float(epoch)).state_dict()
            torch.save(state_dict, tmp_path / f"epoch_{epoch}.pth")
        monitor.save_aver_model("", dict())
        average = torch.load(tmp_path / "3_last_average.pth", weights_only=True)
        for name, param in TiedModel(2.0).state_dict().items():
            if param.is_floating_point():
                torch.testing.assert_close(average[name], param)

    def test_missing_models_are_not_counted(self, monitor, tmp_path):
        for epoch in [1, 3]:
            state_dict = TiedModel(float(epoch)).state_dict()
            torch.save(state_dict, tmp_path / f"epoch_{epoch}.pth")
        monitor.save_aver_model("", dict())
        average = torch.load(tmp_path / "3_last_average.pth", weights_only=True)
        torch.testing.assert_close(average["output.weight"], torch.full((3, 2), 2.0))

    def test_nothing_to_average(self, monitor, tmp_path):
        assert monitor.save_aver_model("", dict()) == ""
        assert list(tmp_path.iterdir()) == []


class TestDataSaving:
    @pytest.fixture
    def monitor(self, tmp_path):
        import logging
        from argparse import Namespace

        from speechain.monitor import TestMonitor

        args = Namespace(
            distributed=False, saving_proc_num=2, train_result_path=str(tmp_path)
        )
        args.bad_cases_selection, args.report_per_steps = None, 1
        args.trust_checkpoint = False
        monitor = TestMonitor.__new__(TestMonitor)
        monitor.logger, monitor.model = logging.getLogger(), torch.nn.Identity()
        monitor.distributed, monitor.result_path = False, str(tmp_path)
        monitor.monitor_init(args, result_path=str(tmp_path))
        yield monitor
        for proc in monitor.data_saving_procs:
            proc.kill()

    @staticmethod
    def put_wavs(monitor, path, num):
        monitor.data_saving_logs_queue.put(
            dict(
                file_format="wav",
                save_path=str(path),
                file_name_list=[f"utt{i}" for i in range(num)],
                file_content_list=[torch.zeros(1600).numpy() for _ in range(num)],
                sample_rate=16000,
                group_ids=None,
            )
        )

    def test_all_the_files_exist_after_waiting(self, monitor, tmp_path):
        for i in range(4):
            self.put_wavs(monitor, tmp_path / f"wav{i}", 5)
        monitor.wait_empty_queues()
        assert len(list(tmp_path.glob("wav*/*.wav"))) == 20

    def test_results_must_match_the_indices(self, monitor):
        """Otherwise, the results behind a skipped instance would be saved with wrong
        indices."""
        monitor.start_epoch(total_step_num=1)
        results = dict(text=dict(format="txt", content=["a", "c"]))
        monitor.step(step_num=1, test_results=results, test_index=["utt0", "utt2"])
        assert monitor.step_info["text"] == dict(utt0="a", utt2="c")
        with pytest.raises(RuntimeError, match="2 results of 'text' for the 3 data"):
            monitor.check_results(results, test_index=["utt0", "utt1", "utt2"])
        # a single value is shared by the whole batch
        results["accuracy"] = dict(format="txt", content=0.5)
        monitor.check_results(results, test_index=["utt0", "utt2"])
        assert results["accuracy"]["content"] == [0.5, 0.5]

    def test_step_does_not_wait_for_killed_processes(
        self, monitor, tmp_path, monkeypatch
    ):
        # it would sleep forever otherwise
        monkeypatch.setattr("speechain.monitor.time.sleep", lambda _: pytest.fail())
        monitor.start_epoch(total_step_num=1)
        for proc in monitor.data_saving_procs:
            proc.kill()
            proc.join()
        for i in range(5 * monitor.saving_proc_num + 1):
            self.put_wavs(monitor, tmp_path / f"wav{i}", 1)
        with pytest.raises(RuntimeError, match="has been killed"):
            monitor.step(step_num=1, test_results=dict(), test_index=[])

    def test_legacy_results_need_trust(self, monitor, tmp_path, monkeypatch):
        """The checkpoints of the previous versions may contain NumPy numbers."""
        monitor.start_epoch(total_step_num=1)
        monitor.step_info["ctc_wer"] = dict(utt0=np.float64(0.5), utt1=np.float64(1))
        (tmp_path / "rank0_tmp").mkdir()
        torch.save(
            dict(start_step=1, monitor=monitor.state_dict()),
            tmp_path / "rank0_tmp" / "checkpoint.pth",
        )
        with pytest.raises(RuntimeError, match="safe mode"):
            monitor.finish_epoch()
        # the process that plots the figures is not started here
        monkeypatch.setattr(monitor, "enqueue", lambda logs: None)
        monkeypatch.setattr(monitor, "empty_queue", lambda: True)
        monitor.trust_checkpoint = True
        with pytest.warns(UserWarning):
            monitor.finish_epoch()
        lines = (tmp_path / "idx2ctc_wer").read_text().splitlines()
        assert lines == ["utt0 0.5", "utt1 1.0"]

    def test_killed_processes_are_reported(self, monitor, tmp_path):
        for proc in monitor.data_saving_procs:
            proc.kill()
        self.put_wavs(monitor, tmp_path / "wav", 5)
        with pytest.raises(RuntimeError, match="has been killed"):
            monitor.wait_empty_queues()
