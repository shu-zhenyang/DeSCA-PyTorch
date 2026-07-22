"""Optional training callbacks."""

from pathlib import Path
from typing import Mapping, Union


class TensorBoardCallback:
    """Write callback metrics to TensorBoard without coupling the core package.

    Importing :mod:`desca` does not require TensorBoard.  Install the optional
    ``logging`` dependency before constructing this callback.
    """

    def __init__(self, log_dir: Union[str, Path]) -> None:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as error:
            raise ImportError(
                "TensorBoardCallback requires `pip install -e '.[logging]'`"
            ) from error
        self.writer = SummaryWriter(log_dir=str(log_dir))

    def __call__(
        self, episode: int, metrics: Mapping[str, float]
    ) -> None:
        for name, value in metrics.items():
            self.writer.add_scalar(name, float(value), global_step=episode)

    def close(self) -> None:
        self.writer.close()

    def __enter__(self) -> "TensorBoardCallback":
        return self

    def __exit__(self, *_args) -> None:
        self.close()
