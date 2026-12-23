import pytest

pytest.importorskip("huggingface_hub")

from speechain.utilbox import hub_util


class TestResolveHubFile:
    def test_local_folder(self, tmp_path):
        (tmp_path / "model.pt").touch()
        path = hub_util.resolve_hub_file(str(tmp_path), "model.pt")
        assert path == str(tmp_path / "model.pt")

    def test_repository_on_the_hub(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            hub_util, "hf_hub_download", lambda **kwargs: calls.append(kwargs) or "path"
        )
        assert hub_util.resolve_hub_file("some/repository", "model.pt") == "path"
        hub_util.resolve_hub_file("some/repository@abc", "model.pt")
        call = dict(repo_id="some/repository", filename="model.pt")
        assert calls == [dict(call, revision=None), dict(call, revision="abc")]


def test_split_revision(tmp_path):
    split = hub_util.split_revision
    assert split("some/repository") == ("some/repository", None)
    assert split("some/repository@abc") == ("some/repository", "abc")
    # '@' is also available in local paths
    path = tmp_path / "model@abc"
    path.mkdir()
    assert split(str(path)) == (str(path), None)
