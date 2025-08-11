# Copyright (C) 2025 RidgeRun, LLC (http://www.ridgerun.com)
# All Rights Reserved.
#
# The contents of this software are proprietary and confidential to RidgeRun,
# LLC. No part of this program may be photocopied, reproduced or translated
# into another programming language without prior written consent of
# RidgeRun, LLC. The user is free to modify the source code after obtaining
# a software license from RidgeRun. All source code changes must be provided
# back to RidgeRun without any encumbrance.

"""Inference pipeline handler."""

# ruff: noqa: E402 TC002
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportAttributeAccessIssue=false

import logging
import os
from pathlib import Path

import gi  # pyright: ignore[reportMissingTypeStubs]

gi.require_version("Gst", "1.0")
gi.require_version("GstApp", "1.0")
from gi.repository import Gst, GstApp  # pyright: ignore[reportMissingTypeStubs]

from ppe_detection.error import InferencePipelineError
from ppe_detection.pipeline.pipeline import Pipeline

logger = logging.getLogger(__name__)

AXELERA_ROOT = Path(os.getenv("AXELERA_FRAMEWORK", "/voyager-sdk"))
DEFAULT_MODEL_PATH = AXELERA_ROOT / "build/yolov8n-ppe/yolov8n-ppe/4/model.json"
DEFAULT_LABELS_PATH = AXELERA_ROOT / "data/ppe/ppe.names"


class InferencePipeline(Pipeline):
    """Handler for GStreamer inference pipeline."""

    def __init__(  # noqa: PLR0913
        self,
        source: str,
        model: str | None = None,
        labels: str | None = None,
        name: str = "ppe-inference",
        appsink_name: str = "appsink",
        ax_task_meta_key: str = "detections",
        *,
        use_double_buffer: bool = True,
    ) -> None:
        """Initialize the inference pipeline.

        Args:
            source (str): Path to the source file for inference.
            model (str, Optional): Path to the model for inference.
            labels (str, Optional): Path to the labels file.
            name (str, Optional): Name of the pipeline instance.
            appsink_name (str, Optional): Name for the `appsink` element.
            ax_task_meta_key (str, Optional): The name for the Axelera inference
                task. Defaults to `detections`.
            use_double_buffer (bool, Optional): Whether to use Axelera's double
                buffering. Defaults to `True`.

        Raises:
            PipelineError: If failed to create the low-level pipeline.
            InferencePipelineError: If failed to initialize.

        """
        self._name = name
        self._appsink_name = appsink_name
        self._ax_task_meta_key = ax_task_meta_key
        self._use_double_buffer = use_double_buffer
        self._source = self._get_source(source)
        self._model = self._get_model(model)
        self._labels = self._get_labels(labels)
        super().__init__(name, self.get_pipeline_description())

        appsink: GstApp.AppSink | None = self._pipeline.get_by_name(self._appsink_name)
        if not appsink:
            err_msg = "Failed to get AppSink element from the pipeline."
            logger.error(err_msg)
            raise InferencePipelineError(err_msg)
        self._appsink = appsink

    @property
    def labels(self) -> Path:
        """Get the labels file path."""
        return self._labels

    def pull_sample(self) -> Gst.Sample | None:  # pyright: ignore[reportUnknownParameterType]
        """Get the latest sample from the pipeline.

        Returns:
            Gst.Sample | None: The appsink sample, or None if EOS.

        Raises:
            InferencePipelineError: When the pipeline fails to provide a sample.

        """
        if self._appsink.is_eos():
            msg = f"[{self._name}] Pipeline reached End-Of-Stream."
            logger.info(msg)
            return None

        sample: Gst.Sample | None = self._appsink.pull_sample()
        if not sample:
            msg = f"[{self._name}] No sample received from AppSink"
            logger.error(msg)
            raise InferencePipelineError(msg)
        return sample

    def _get_source(self, source: str) -> Path:
        path = Path(source)
        self._path_exists(path, file_type="source")
        return path

    def _get_model(self, model: str | None) -> Path:
        path = DEFAULT_MODEL_PATH if not model else Path(model)
        self._path_exists(path, file_type="model")
        return path

    def _get_labels(self, labels: str | None) -> Path:
        path = DEFAULT_LABELS_PATH if not labels else Path(labels)
        self._path_exists(path, file_type="labels")
        return path

    def _path_exists(self, path: Path, file_type: str) -> None:
        if not path.exists():
            msg = f"Inference {file_type} file not found: '{path}'"
            logger.error(msg)
            raise InferencePipelineError(msg)

    def get_pipeline_description(self) -> str:
        """Get the inference pipeline description."""
        return (
            f"filesrc location={self._source} !\n"
            "decodebin force-sw-decoders=true "
            '  caps="video/x-raw(ANY)" '
            "  expose-all-streams=false !\n"
            "axinplace "
            "  lib=libinplace_addstreamid.so "
            "  mode=meta "
            '  options="stream_id:0" !\n'
            "videoconvert !\n"
            'capsfilter caps="video/x-raw, format=RGBA" !\n'
            "queue max-size-buffers=4 max-size-time=0 max-size-bytes=0 !\n"
            "axinferencenet\n"
            '    name="inference-task0"\n'
            f'    model="{self._model}"\n'
            f"    double-buffer={str(self._use_double_buffer).lower()}\n"
            "    dmabuf_inputs=true\n"
            "    dmabuf_outputs=true\n"
            "    num_children=0\n"
            '    preprocess0_lib="libtransform_resize.so"\n'
            '    preprocess0_options="width:640;height:640;padding:114;to_tensor:1;letterbox:1;scale_up:1"\n'  # noqa: E501
            '    preprocess1_lib="libinplace_normalize.so"\n'
            '    preprocess1_options="mean:0.;std:1.;simd:avx2;'
            'quant_scale:0.003921568859368563;quant_zeropoint:-128"\n'
            '    preprocess1_mode="write"\n'
            '    preprocess2_lib="libtransform_padding.so"\n'
            '    preprocess2_options="padding:0,0,1,1,1,15,0,0;fill:0"\n'
            '    preprocess2_batch="4"\n'
            '    postprocess0_lib="libdecode_yolov8.so"\n'
            f'    postprocess0_options="meta_key:{self._ax_task_meta_key};classes:10;confidence_threshold:0.25;'  # noqa: E501
            "scales:0.09066108614206314,0.10102986544370651,0.08877569437026978,"
            "0.09918921440839767,0.12060578167438507,0.13610665500164032;"
            "padding:0,0,0,0,0,0,0,0|0,0,0,0,0,0,0,0|0,0,0,0,0,0,0,0|"
            "0,0,0,0,0,0,0,54|0,0,0,0,0,0,0,54|0,0,0,0,0,0,0,54;"
            "zero_points:-47,-30,-54,107,103,92;topk:30000;multiclass:0;"
            f"classlabels_file:{self._labels};model_width:640;model_height:640;"
            'scale_up:1;letterbox:1"\n'
            '    postprocess0_mode="read"\n'
            '    postprocess1_lib="libinplace_nms.so"\n'
            f'    postprocess1_options="meta_key:{self._ax_task_meta_key};max_boxes:300;'  # noqa: E501
            'nms_threshold:0.45;class_agnostic:1;location:CPU" !\n'
            f"appsink name={self._appsink_name} max-buffers=4 drop=false sync=false"
        )
