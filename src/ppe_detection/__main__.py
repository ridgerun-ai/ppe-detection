# Copyright (C) 2025 RidgeRun, LLC (http://www.ridgerun.com)
# All Rights Reserved.
#
# The contents of this software are proprietary and confidential to RidgeRun,
# LLC. No part of this program may be photocopied, reproduced or translated
# into another programming language without prior written consent of
# RidgeRun, LLC. The user is free to modify the source code after obtaining
# a software license from RidgeRun. All source code changes must be provided
# back to RidgeRun without any encumbrance.

"""Main entry point PPE detection demo."""

import typer

from ppe_detection.app import App
from ppe_detection.inference import PPEDetection
from ppe_detection.logger import Logger, LogLevel
from ppe_detection.pipeline import (
    DEFAULT_LABELS_PATH,
    DEFAULT_MODEL_PATH,
)

logger = Logger.get_logger()

log_level_option = typer.Option(
    default=LogLevel.INFO,
    help="Level for log message.",
)


def run_demo(  # noqa: PLR0913
    model: str = typer.Option(
        default=None,
        help="Path to the PPE detection model.",
        show_default=str(DEFAULT_MODEL_PATH),
    ),
    labels: str = typer.Option(
        default=None,
        help="Path to the labels files for the PPE detection model.",
        show_default=str(DEFAULT_LABELS_PATH),
    ),
    person_threshold: int = typer.Option(
        default=50,
        help="Confidence threshold to accept person detections, in percentage.",
    ),
    *,
    use_double_buffer: bool = typer.Option(
        default=True,
        help="Whether to use Axelera double buffering.",
    ),
    share: bool = typer.Option(
        default=False,
        help="Whether to create a publicly shareable link for the demo. ",
    ),
    log_level: LogLevel = log_level_option,
) -> None:
    """Run the PPE detection demo."""
    Logger.init(log_level)
    ppe = PPEDetection(
        model, labels, person_threshold, use_double_buffer=use_double_buffer
    )
    app = App(ppe)
    app.launch(share=share)


def main() -> None:
    """Run the main entry point of the PPE demo."""
    typer.run(run_demo)


if __name__ == "__main__":
    main()
