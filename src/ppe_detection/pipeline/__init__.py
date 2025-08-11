# Copyright (C) 2025 RidgeRun, LLC (http://www.ridgerun.com)
# All Rights Reserved.
#
# The contents of this software are proprietary and confidential to RidgeRun,
# LLC. No part of this program may be photocopied, reproduced or translated
# into another programming language without prior written consent of
# RidgeRun, LLC. The user is free to modify the source code after obtaining
# a software license from RidgeRun. All source code changes must be provided
# back to RidgeRun without any encumbrance.

"""Package definition for pipeline handling."""

from ppe_detection.pipeline.inference import (
    DEFAULT_LABELS_PATH,
    DEFAULT_MODEL_PATH,
    InferencePipeline,
)
from ppe_detection.pipeline.pipeline import Pipeline

__all__ = ["DEFAULT_LABELS_PATH", "DEFAULT_MODEL_PATH", "InferencePipeline", "Pipeline"]
