import os
from typing import Optional, Tuple

from huggingface_hub import hf_hub_download

from speechain.utilbox.import_util import parse_path_args


def split_revision(name: str) -> Tuple[str, Optional[str]]:
    """Split the name of a pretrained model into its source and revision.

    Args:
        name: str
            Either the path of a local model or the name of a repository on HuggingFace Hub. The latter may be followed
            by '@' and a commit hash, e.g., 'Qwen/Qwen2.5-0.5B@060db6499f32faf8b98477b0a26969ef7d8b9987', so that the
            model never changes even if the repository is updated.

    Returns: Tuple[str, Optional[str]]
        The absolute path or repository name, and the revision. The revision is None if it is not given.
    """
    local_path = parse_path_args(name)
    if os.path.exists(local_path):
        return local_path, None
    repository, _, revision = name.partition("@")
    return repository, revision or None


def resolve_hub_file(repository: str, filename: str) -> str:
    """Get the path of a file that may be hosted on HuggingFace Hub.

    Args:
        repository: str
            Either the path of a local folder or the name of a repository on HuggingFace Hub, which may be followed by
            '@' and a commit hash.
        filename: str
            The name of the file in the repository.

    Returns: str
        The path of the file on your machine. The files on HuggingFace Hub are downloaded in the first use.
    """
    source, revision = split_revision(repository)
    local_path = os.path.join(parse_path_args(source), filename)
    if os.path.exists(local_path):
        return local_path
    return hf_hub_download(repo_id=source, filename=filename, revision=revision)
