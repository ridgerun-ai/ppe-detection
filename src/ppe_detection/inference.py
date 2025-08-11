# Copyright (C) 2025 RidgeRun, LLC (http://www.ridgerun.com)
# All Rights Reserved.
#
# The contents of this software are proprietary and confidential to RidgeRun,
# LLC. No part of this program may be photocopied, reproduced or translated
# into another programming language without prior written consent of
# RidgeRun, LLC. The user is free to modify the source code after obtaining
# a software license from RidgeRun. All source code changes must be provided
# back to RidgeRun without any encumbrance.

"""PPE Detection inference."""

# ruff: noqa: E402
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportAttributeAccessIssue=false

import logging
import time
from collections.abc import Generator
from enum import Enum
from typing import TYPE_CHECKING, Any

import cv2
import gi  # pyright: ignore[reportMissingTypeStubs]
import matplotlib.pyplot as plt
from cv2.typing import MatLike, Size
from numpy.typing import NDArray

gi.require_version("Gst", "1.0")
if TYPE_CHECKING:
    import numpy as np
    from gi.repository import (  # pyright: ignore[reportMissingTypeStubs]
        Gst,
    )

from axelera import types  # pyright: ignore[reportMissingImports]
from axelera.app import meta  # pyright: ignore[reportMissingImports]
from axelera.app.pipe.frame_data import (  # pyright: ignore[reportMissingImports]
    FrameResult,
)

from ppe_detection.error import InferenceError, InferencePipelineError, PipelineError
from ppe_detection.pipeline import InferencePipeline

logger = logging.getLogger(__name__)


class Color(Enum):
    """BGR colors."""

    BLACK = (0, 0, 0)
    RED = (0, 0, 255)
    BLUE = (255, 0, 0)
    ORANGE = (0, 140, 255)


class PPEDetection:
    """Inference tool for PPE detection."""

    def __init__(
        self,
        model: str | None = None,
        labels: str | None = None,
        person_threshold: int = 50,
        ax_task_meta_key: str = "detections",
        *,
        use_double_buffer: bool = True,
    ) -> None:
        """Initialize the inference.

        Args:
            model (str, Optional): Path to the model for inference.
            labels (str, Optional): Path to the labels file.
            person_threshold (int, Optional): Confidence threshold to accept person
                detections. Defaults to 60 (60%).
            ax_task_meta_key (str, Optional): The name for the Axelera inference
                task. Defaults to `detections`.
            use_double_buffer (bool, Optional): Whether to use Axelera's double
                buffering. Defaults to `True`.

        """
        self._model = model
        self._labels = labels
        self._person_threshold = person_threshold
        self._ax_task_meta_key = ax_task_meta_key
        self._use_double_buffer = use_double_buffer
        self._frame_number = 0
        self._stream_id = 0
        self._decoder = meta.GstDecoder()
        self._show_labels = ["Person", "Hardhat", "Safety Vest"]
        self._safety_labels = ["Hardhat", "Safety Vest"]
        self._label_colors = self._get_label_colors(self._show_labels)
        self._stream_meta_key = meta.GstMetaInfo("stream_id", "stream_meta")

    def _get_label_colors(
        self, labels: list[str], cmap_name: str = "viridis"
    ) -> dict[str, tuple[int, int, int]]:
        """Assign each label a distinct BGR color from a colormap.

        Args:
            labels (list[str]): The list of labels.
            cmap_name (str, Optional): The colormap to use. Defaults to viridis.

        Returns:
            dict[str, tuple[int, int, int]]: A dictionary of assigned colors per
                label.

        """
        cmap = plt.cm.get_cmap(cmap_name)
        n = len(labels)
        colors = {}

        for i, label in enumerate(labels):
            # Evenly spaced positions between 0 and 1
            r, g, b, _ = cmap(i / n)
            bgr_color = (int(b * 255), int(g * 255), int(r * 255))
            colors[label] = bgr_color
        return colors

    def _start(self) -> None:
        logger.info("Starting PPE Detection")
        if not self._pipeline:
            msg = (
                "Failed to start PPE Detection: the inference pipeline has not "
                "been created yet"
            )
            logger.error(msg)
            raise InferenceError(msg)
        try:
            self._pipeline.start()
        except PipelineError as e:
            msg = "Failed to start PPE Detection inference pipeline"
            logger.exception(msg)
            raise InferenceError(msg) from e

    def _stop(self) -> None:
        logger.info("Stopping PPE Detection")
        if not self._pipeline:
            msg = (
                "Failed to stop PPE Detection: the inference pipeline has not "
                "been created yet"
            )
            logger.error(msg)
            raise InferenceError(msg)
        try:
            self._pipeline.stop()
        except PipelineError as e:
            msg = "Failed to stop PPE Detection inference pipeline"
            logger.exception(msg)
            raise InferenceError(msg) from e

    def _create_pipeline(self, source: str) -> None:
        try:
            self._pipeline = InferencePipeline(
                source,
                self._model,
                self._labels,
                use_double_buffer=self._use_double_buffer,
            )
        except (InferencePipelineError, PipelineError) as e:
            msg = "Failed to create the PPE Detection inference pipeline."
            logger.exception(msg)
            raise InferenceError(msg) from e

    def run(self, source: str) -> Generator[MatLike, None, None]:
        """Run the PPE Detection.

        Args:
            source (str): Path to the source file for inference.

        Yields:
            MatLike: The inference frame results in BGR format.

        Raises:
            InferenceError: If the inference pipeline couldn't be created or
                started, or if an error ocurred during the PPE detection.

        """
        self._create_pipeline(source)
        self._start()
        try:
            yield from self._run()
        except KeyboardInterrupt:
            logger.info("User interruption: terminating PPE Detection")
        finally:
            self._stop()

    def _run(self) -> Generator[MatLike, None, None]:
        while True:
            try:
                sample = self._pipeline.pull_sample()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            except InferencePipelineError as e:
                msg = "Failed to obtain PPE Detection sample"
                logger.exception(msg)
                raise InferenceError(msg) from e

            if not sample:
                break  # End-Of-Stream

            self._frame_number += 1
            buffer: Gst.Buffer | None = sample.get_buffer()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            if not buffer:
                msg = "Failed to obtain PPE Detection buffer"
                logger.error(msg)
                raise InferenceError(msg)

            image = types.Image.fromgst(sample)
            ax_meta = meta.AxMeta(str(self._frame_number), ground_truth=None)

            gst_task_meta = self._decoder.extract_all_meta(buffer)
            # Pop here so that the stream_id is not treated as a normal meta element
            stream_data = gst_task_meta.pop(self._stream_meta_key, (self._stream_id, 0))

            stream_id, timestamp = (
                stream_data
                if isinstance(stream_data, tuple)
                else (
                    stream_data.get("stream_id", self._streamid),
                    stream_data.get("timestamp", 0),
                )
            )
            frame_result = FrameResult(
                image=image,
                meta=ax_meta,
                stream_id=stream_id,
                src_timestamp=timestamp,
                sink_timestamp=time.time(),
            )
            self._create_meta_instances_from_frame(frame_result, gst_task_meta)  # pyright: ignore[reportUnknownArgumentType]
            np_frame: NDArray[Any] = image.asarray()
            bgr_frame = cv2.cvtColor(np_frame, cv2.COLOR_RGB2BGR)  # pyright: ignore[reportUnknownArgumentType]

            detection_meta: meta.ObjectDetectionMeta = frame_result.meta[
                self._ax_task_meta_key
            ]
            bbox_frame = self._draw(bgr_frame, detection_meta)  # pyright: ignore[reportUnknownArgumentType]
            cv2.imwrite(f"/out/frame_{self._frame_number}.png", bbox_frame)
            yield bbox_frame

    def _draw(
        self,
        frame: NDArray[Any],
        detection_meta: meta.ObjectDetectionMeta,  # pyright: ignore[reportUnknownParameterType]
    ) -> MatLike:
        """Draw detections and labels and highlight safety hazards."""
        bboxes: NDArray[Any] = detection_meta.boxes
        ids: list[int] = detection_meta.class_ids
        labels: list[str] = detection_meta.labels
        scores: NDArray[np.float32] = detection_meta.scores

        person_bboxes: list[NDArray[Any]] = []
        safety_items: list[tuple[str, NDArray[Any]]] = []

        for bbox, class_id, score in zip(bboxes, ids, scores, strict=False):  # pyright: ignore[reportUnknownArgumentType]
            label = labels[class_id]
            if label not in self._show_labels:
                continue

            score_p = int(score * 100)
            if label in self._safety_labels:
                safety_items.append((label, bbox))  # pyright: ignore[reportUnknownArgumentType]
            else:
                if score_p < self._person_threshold:
                    continue
                person_bboxes.append(bbox)

            text = f"{label} {score_p}%"
            self._draw_bounding_box(frame, bbox, text, self._label_colors[label])  # pyright: ignore[reportUnknownArgumentType]

        for bbox in person_bboxes:
            if not self._person_is_safe(bbox, safety_items):
                self._tint_bbox(frame, bbox)

        return frame

    def _draw_bounding_box(
        self,
        frame: NDArray[Any],
        bbox: NDArray[Any],
        text: str,
        color: tuple[int, int, int] = Color.BLUE.value,
        thickness: int = 2,
    ) -> None:
        """Draw a single bounding box on a frame."""
        x1, y1, x2, y2 = map(int, bbox[:4])
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        if text:
            self._draw_label(frame, text, bbox)

    def _draw_label(  # noqa: PLR0913
        self,
        frame: MatLike,
        text: str,
        bbox: NDArray[Any],
        pad: int = 3,
        font_scale: float = 0.5,
        thickness: int = 1,
    ) -> None:
        """Draw a text label with a rectangle background."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        _, frame_width = frame.shape[:2]
        text_size = cv2.getTextSize(text, font, font_scale, thickness)

        bg_left, bg_top, bg_right, bg_bottom = self._get_label_background_coords(
            bbox, text_size, frame_width, pad
        )

        cv2.rectangle(
            frame,
            (bg_left, bg_top),
            (bg_right, bg_bottom),
            Color.BLACK.value,
            thickness=cv2.FILLED,
        )

        _, baseline = text_size
        text_x = bg_left + pad
        text_y = bg_bottom - baseline - pad
        cv2.putText(
            frame,
            text,
            (text_x, text_y),
            font,
            font_scale,
            Color.ORANGE.value,
            thickness,
            cv2.LINE_AA,
        )

    def _get_label_background_coords(
        self,
        bbox: NDArray[Any],
        text_size: tuple[Size, int],
        frame_width: int,
        pad: int,
    ) -> tuple[int, int, int, int]:
        """Calculate the coordinates for the label background."""
        x1, y1, _, _ = map(int, bbox[:4])
        (text_w, text_h), baseline = text_size

        bg_left = x1
        bg_right = x1 + text_w + pad * 2
        bg_bottom = y1
        bg_top = y1 - (text_h + baseline + pad * 2)

        # If there's no room bbox, put label inside bbox
        if bg_top < 0:
            bg_top = y1
            bg_bottom = y1 + text_h + baseline + pad * 2

        # Clamp horizontally
        if bg_right > frame_width:
            shift = bg_right - frame_width
            bg_left -= shift
            bg_right -= shift
            if bg_left < 0:
                bg_left, bg_right = 0, min(text_w + pad * 2, frame_width)

        return int(bg_left), int(bg_top), int(bg_right), int(bg_bottom)

    def _person_is_safe(
        self, person_bbox: NDArray[Any], safety_items: list[tuple[str, NDArray[Any]]]
    ) -> bool:
        """Determine whether a detected person is considered safe.

        A person is considered safe if all safety items defined in
        `self._safety_labels` (e.g., "Hardhat", "Safety Vest")
        overlap with their bounding box.

        Args:
            person_bbox (NDArray[Any]): Bounding box of the detected person,
                in (x1, y1, x2, y2) format.
            safety_items (list[tuple[str, NDArray[Any]]]): List of safey items
                containing the safety item label and its bounding box.

        Returns:
            True if the person has all required safety items overlapping,
            otherwise False.

        """
        found = set()
        required = set(self._safety_labels)

        for label, bbox in safety_items:
            if label in found:
                continue
            if not self._overlaps(person_bbox, bbox):
                continue
            found.add(label)
            if found == required:
                return True
        return False

    def _overlaps(self, b1: NDArray[Any], b2: NDArray[Any]) -> bool:
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        return inter_area > 0

    def _tint_bbox(
        self,
        frame: NDArray[Any],
        bbox: NDArray[Any],
        color: tuple[int, int, int] = Color.RED.value,
        alpha: float = 0.4,
    ) -> None:
        """Draw a semi-transparent colored rectangle over the given bbox."""
        overlay = frame.copy()
        x1, y1, x2, y2 = map(int, bbox[:4])
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness=cv2.FILLED)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    def _create_meta_instances_from_frame(
        self,
        frame_result: FrameResult,  # pyright: ignore[reportUnknownParameterType]
        gst_task_meta: dict,  # pyright: ignore[reportUnknownParameterType, reportMissingTypeArgument]
    ) -> None:
        ax_meta: meta.AxMeta = frame_result.meta

        for gst_meta_info, task_meta in (gst_task_meta or {}).items():
            self._create_meta_instances_from_gst_task_meta(
                ax_meta,  # pyright: ignore[reportUnknownArgumentType]
                gst_meta_info,  # pyright: ignore[reportUnknownArgumentType]
                task_meta,  # pyright: ignore[reportUnknownArgumentType]
            )

    def _create_meta_instances_from_gst_task_meta(
        self,
        ax_meta: meta.AxMeta,  # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
        gst_meta_info,  # noqa: ANN001 # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
        task_meta,  # noqa: ANN001 # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
    ) -> None:
        # Matches task category in 'yolov8n-ppe.yaml'
        if not isinstance(task_meta, meta.ObjectDetectionMeta):  # pyright: ignore[reportUnknownArgumentType]
            msg = "Task category not supported"
            logger.error(msg)
            raise InferenceError(msg)

        # Get labels
        with self._pipeline.labels.open() as f:
            lines = f.readlines()
            labels = [line.strip() for line in lines if line.strip()]

        # Marhces task name defined in 'yolov8n-ppe.yaml'
        gst_meta_key = gst_meta_info.task_name  # 'detections' task name
        model_info_labels_dict = {gst_meta_key: labels}

        # Model inference metadata
        model_meta = meta.ObjectDetectionMeta.create_immutable_meta(
            boxes=task_meta.boxes,
            scores=task_meta.scores,
            class_ids=task_meta.class_ids,
            labels=model_info_labels_dict.get(gst_meta_key),  # pyright: ignore[reportUnknownArgumentType]
            make_extra_info_mutable=True,
        )

        # Add ObjectDetectionMeta to general AxMeta
        ax_meta.add_instance(
            gst_meta_key,
            model_meta,
            master_meta_name=gst_meta_info.master,
            subframe_index=gst_meta_info.subframe_index,
        )
