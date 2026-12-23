import os

from huggingface_hub import hf_hub_download

from speechain.utilbox.import_util import parse_path_args


def resolve_hub_file(repository: str, filename: str) -> str:
    """Get the path of a file that may be hosted on HuggingFace Hub.

    Args:
        repository: str
            Either the path of a local folder or the name of a repository on HuggingFace Hub.
        filename: str
            The name of the file in the repository.

    Returns: str
        The path of the file on your machine. The files on HuggingFace Hub are downloaded in the first use.
    """
    local_path = os.path.join(parse_path_args(repository), filename)
    if os.path.exists(local_path):
        return local_path
    return hf_hub_download(repo_id=repository, filename=filename)
