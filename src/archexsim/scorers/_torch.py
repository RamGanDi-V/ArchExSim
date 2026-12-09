from __future__ import annotations


def torch_available() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False, "Install extras: pip install -e '.[scorers]'"
    return True, ""


def device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
