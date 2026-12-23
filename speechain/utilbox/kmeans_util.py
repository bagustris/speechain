import os

import numpy as np
import torch
from joblib import numpy_pickle


class _Placeholder:
    """The substitute for the pickled classes, which only holds their attributes."""


class _NumericArrayWrapper(numpy_pickle.NumpyArrayWrapper):
    """The reader of the NumPy arrays dumped by joblib.

    The arrays of Python objects are refused because some versions of joblib unpickle them without any restriction.
    """

    def read(self, unpickler, *args, **kwargs) -> np.ndarray:
        if not isinstance(self.dtype, np.dtype) or self.dtype.kind not in "biuf":
            raise RuntimeError(
                "There are non-numeric arrays in the K-means file, which are not necessary for a K-means model!"
            )
        # the flags of the data type (e.g., `hasobject`) can be forged by the file, so the data type is built again
        self.dtype = np.dtype(self.dtype.str)
        return self.read_array(unpickler, *args, **kwargs)


class _KMeansUnpickler(numpy_pickle.NumpyUnpickler):
    """The unpickler that can only restore the numeric arrays in a K-means model.

    Unpickling a file normally executes the code it refers to. In this class, the scikit-learn estimator is replaced by
    an empty placeholder and any other object is refused, so no code in the file is executed.
    """

    def find_class(self, module: str, name: str):
        if module.startswith("sklearn.cluster.") and name.endswith("KMeans"):
            return _Placeholder
        elif (module, name) == ("joblib.numpy_pickle", "NumpyArrayWrapper"):
            return _NumericArrayWrapper
        elif (module, name) == ("numpy", "ndarray"):
            # the array class is only mentioned in the file, so there is no need to make it callable
            return _Placeholder
        elif (module, name) == ("numpy", "dtype"):
            return np.dtype
        raise RuntimeError(
            f"The K-means file refers to {module}.{name}, which is not necessary for a K-means model! "
            f"If you trust this file, please save its centroid matrix as a '.npy' file and use that one instead."
        )


def load_kmeans_centroids(kmeans_path: str) -> torch.Tensor:
    """Load the centroids of a K-means model.

    Args:
        kmeans_path: str
            The path of the K-means model. It can be either a scikit-learn estimator dumped by joblib or a centroid
            matrix saved in the format of '.npy' or '.pt'.

    Returns: torch.Tensor
        The centroid matrix in the shape of (centroid_num, feat_dim).
    """
    extension = os.path.splitext(kmeans_path)[1]
    if extension == ".npy":
        centroids = np.load(kmeans_path, allow_pickle=False)
    elif extension == ".pt":
        centroids = torch.load(kmeans_path, map_location="cpu", weights_only=True)
    else:
        with open(kmeans_path, "rb") as f:
            estimator = _KMeansUnpickler(
                kmeans_path, f, ensure_native_byte_order=True
            ).load()
        centroids = estimator.cluster_centers_
    centroids = torch.as_tensor(centroids, dtype=torch.float32)
    assert (
        centroids.dim() == 2
    ), f"The centroids must be a matrix, but got the shape {tuple(centroids.shape)}!"
    return centroids
