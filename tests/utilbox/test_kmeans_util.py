import contextlib
import os
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
from joblib import numpy_pickle

torch = pytest.importorskip("torch")

from speechain.utilbox import kmeans_util
from speechain.utilbox.kmeans_util import load_kmeans_centroids

CENTROIDS = np.arange(12, dtype=np.float32).reshape(4, 3)


class MiniBatchKMeans:
    """The estimator pretending to come from scikit-learn, which may not be installed."""

    def __init__(self, **attributes):
        self.__dict__.update(attributes)


MiniBatchKMeans.__module__ = "sklearn.cluster._kmeans"


class Malicious:
    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return os.system, (f"touch {self.path}",)


@pytest.fixture
def dump(monkeypatch, tmp_path):
    """Dump an estimator by joblib in the way of the released K-means models."""
    import sys
    from types import ModuleType

    module = ModuleType("sklearn.cluster._kmeans")
    module.MiniBatchKMeans = MiniBatchKMeans
    path = str(tmp_path / "kmeans.bin")

    def _dump(obj):
        with monkeypatch.context() as m:
            for name in ["sklearn", "sklearn.cluster"]:
                m.setitem(sys.modules, name, ModuleType(name))
            m.setitem(sys.modules, "sklearn.cluster._kmeans", module)
            joblib.dump(obj, path)
        return path

    return _dump


class TestLoadKMeansCentroids:
    def test_estimator(self, dump):
        path = dump(MiniBatchKMeans(cluster_centers_=CENTROIDS, n_clusters=4))
        centroids = load_kmeans_centroids(path)
        assert centroids.dtype == torch.float32
        np.testing.assert_array_equal(centroids.numpy(), CENTROIDS)

    def test_matrix_files(self, tmp_path):
        np.save(tmp_path / "centroids.npy", CENTROIDS)
        torch.save(torch.from_numpy(CENTROIDS), tmp_path / "centroids.pt")
        for name in ["centroids.npy", "centroids.pt"]:
            centroids = load_kmeans_centroids(str(tmp_path / name))
            np.testing.assert_array_equal(centroids.numpy(), CENTROIDS)

    def test_code_in_the_file_is_not_executed(self, dump, tmp_path):
        flag = tmp_path / "executed"
        path = dump(
            MiniBatchKMeans(cluster_centers_=CENTROIDS, other=Malicious(str(flag)))
        )
        with pytest.raises(RuntimeError, match="system"):
            load_kmeans_centroids(path)
        assert not flag.exists()

    def test_code_in_an_object_array_is_not_executed(self, dump, tmp_path):
        flag = tmp_path / "executed"
        array = np.array([Malicious(str(flag)), None], dtype=object)
        path = dump(MiniBatchKMeans(cluster_centers_=CENTROIDS, other=array))
        with pytest.raises(RuntimeError, match="non-numeric"):
            load_kmeans_centroids(path)
        assert not flag.exists()

    def test_forged_dtype(self):
        # the bytes in the file would be regarded as the pointers of Python objects
        forged_dtype = np.dtype("O", False, True)
        forged_dtype.__setstate__((3, "|", None, None, None, -1, -1, 0))
        assert not forged_dtype.hasobject
        for dtype in [forged_dtype, SimpleNamespace(kind="f", hasobject=True)]:
            wrapper = kmeans_util._NumericArrayWrapper(np.ndarray, (1,), "C", dtype)
            with pytest.raises(RuntimeError, match="non-numeric"):
                wrapper.read(None)

    def test_forged_flags_of_a_numeric_dtype(self, dump, tmp_path):
        # some versions of joblib unpickle the array without restriction if its data type is flagged as objects
        flag = tmp_path / "executed"

        class ForgedWrapper(numpy_pickle.NumpyArrayWrapper):
            def __reduce__(self):
                dtype = np.dtype("f8", False, True)
                dtype.__setstate__((3, "<", None, None, None, -1, -1, 63))
                assert dtype.kind == "f" and dtype.hasobject
                state = {**self.__dict__, "dtype": dtype}
                args = (np.ndarray, self.shape, self.order, dtype)
                return numpy_pickle.NumpyArrayWrapper, args, state

        class ForgedPickler(numpy_pickle.NumpyPickler):
            def _create_array_wrapper(self, array):
                wrapper = super()._create_array_wrapper(array)
                wrapper.__class__ = ForgedWrapper
                return wrapper

        path = str(tmp_path / "kmeans.bin")
        array = np.array([Malicious(str(flag)), None], dtype=object)
        with open(path, "wb") as f:
            ForgedPickler(f).dump(array)
        with contextlib.suppress(Exception):
            load_kmeans_centroids(path)
        assert not flag.exists()

    def test_not_a_matrix(self, tmp_path):
        np.save(tmp_path / "centroids.npy", CENTROIDS[0])
        with pytest.raises(AssertionError):
            load_kmeans_centroids(str(tmp_path / "centroids.npy"))

    def test_only_kmeans_classes_are_replaced(self, dump):
        unpickler = kmeans_util._KMeansUnpickler
        path = dump(MiniBatchKMeans(cluster_centers_=CENTROIDS))
        with open(path, "rb") as f:
            loader = unpickler(path, f, ensure_native_byte_order=True)
            with pytest.raises(RuntimeError):
                loader.find_class("sklearn.pipeline", "Pipeline")
            with pytest.raises(RuntimeError):
                loader.find_class("builtins", "eval")
            # the bytes in the file could be regarded as the pointers of Python objects by the real class
            assert loader.find_class("numpy", "ndarray") is not np.ndarray
