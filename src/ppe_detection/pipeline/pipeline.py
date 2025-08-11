# Copyright (C) 2025 RidgeRun, LLC (http://www.ridgerun.com)
# All Rights Reserved.
#
# The contents of this software are proprietary and confidential to RidgeRun,
# LLC. No part of this program may be photocopied, reproduced or translated
# into another programming language without prior written consent of
# RidgeRun, LLC. The user is free to modify the source code after obtaining
# a software license from RidgeRun. All source code changes must be provided
# back to RidgeRun without any encumbrance.

"""GStreamer pipeline handler."""

# ruff: noqa: E402
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportAttributeAccessIssue=false

import logging

import gi  # pyright: ignore[reportMissingTypeStubs]

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # pyright: ignore[reportMissingTypeStubs]

from ppe_detection.error import PipelineError

logger = logging.getLogger(__name__)


class Pipeline:
    """Handler for GStreamer pipelines."""

    def __init__(self, name: str, pipeline_description: str) -> None:
        """Initialize a GStreamer pipeline.

        Args:
            name (str): Name of the pipeline instance.
            pipeline_description (str): GStreamer pipeline description string..

        Raises:
            PipelineError: If the pipeline cannot be created.

        """
        self._name = name
        msg = f"Creating pipeline '{self._name}':\n{pipeline_description}"
        logger.info(msg)

        Gst.init()
        try:
            pipe: Gst.Pipeline | None = Gst.parse_launch(pipeline_description)
        except GLib.Error as e:
            msg = f"Failed to create pipeline '{self._name}'"
            logger.exception(msg)
            raise PipelineError(msg) from e

        if not pipe:
            msg = f"Failed to create pipeline '{self._name}'"
            logger.error(msg)
            raise PipelineError(msg)
        self._pipeline: Gst.Pipeline = pipe

    def start(self) -> None:
        """Start the GStreamer pipeline.

        Raises:
            PipelineError: If can't start the pipeline.

        """
        msg = f"[{self._name}] Starting pipeline..."
        logger.info(msg)
        ret: Gst.StateChangeReturn = self._pipeline.set_state(Gst.State.PLAYING)  # pyright: ignore[reportOptionalMemberAccess]
        if ret == Gst.StateChangeReturn.FAILURE:
            msg = f"[{self._name}] Failed to start pipeline."
            logger.error(msg)
            raise PipelineError(msg)

    def stop(self) -> None:
        """Stop the GStreamer pipeline.

        Raises:
            PipelineError: If can't stop the pipeline.

        """
        msg = f"[{self._name}] Stopping pipeline..."
        logger.info(msg)
        ret: Gst.StateChangeReturn = self._pipeline.set_state(Gst.State.NULL)  # pyright: ignore[reportOptionalMemberAccess]
        if ret == Gst.StateChangeReturn.FAILURE:
            msg = f"[{self._name}] Failed to stop pipeline."
            logger.error(msg)
            raise PipelineError(msg)
        msg = f"[{self._name}] Pipeline stopped successfully"
        logger.info(msg)
