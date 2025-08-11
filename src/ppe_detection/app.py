# Copyright (C) 2025 RidgeRun, LLC (http://www.ridgerun.com)
# All Rights Reserved.
#
# The contents of this software are proprietary and confidential to RidgeRun,
# LLC. No part of this program may be photocopied, reproduced or translated
# into another programming language without prior written consent of
# RidgeRun, LLC. The user is free to modify the source code after obtaining
# a software license from RidgeRun. All source code changes must be provided
# back to RidgeRun without any encumbrance.

"""Gradio application for PPE detection demo."""

import tempfile
from pathlib import Path

import cv2
import gradio as gr
from tqdm import tqdm

from ppe_detection.inference import PPEDetection


class App:
    """Gradio application."""

    def __init__(
        self,
        detection: PPEDetection,
        title: str = "RR.ai PPE Detection Demo",
        css: str = "assets/styles.css",
        header_html: str = "assets/header.html",
        favicon: str = "assets/icon.png",
    ) -> None:
        """Initialize the Gradio application.

        Args:
            detection (PPEDetection): The handler for PPE detection.
            title (str): The tab title to display when the App is opened.
            css (str): Path to the CSS file.
            header_html (str): Path to the HTML file to use as a header.
            favicon (str): Path to the favicon.

        """
        self._detection = detection
        self._favicon = favicon
        self._logo_paths = ["assets/light_logo.png", "assets/dark_logo.png"]
        self._demo = gr.Blocks(title=title, css=self._read_file(css))
        self._header_html = self._read_file(filepath=header_html)
        self._build_blocks()

    def _read_file(self, filepath: str) -> str:
        path = Path(filepath)
        try:
            with path.open() as f:
                content = f.read()
        except FileNotFoundError as e:
            msg = f"File '{path}' does not exist"
            raise ValueError(msg) from e
        except OSError as e:
            msg = f"Failed to open file: '{path}'"
            raise ValueError(msg) from e
        return content

    def _enable_button(self, input_video: str | None) -> gr.Button:
        if input_video:
            return gr.Button(interactive=True)
        return gr.Button(interactive=False)

    def _process_video(
        self,
        video: str,
        _progress: gr.Progress = gr.Progress(track_tqdm=True),  # noqa: B008
    ) -> str:
        """Run PPE detection on the input video.

        Args:
            video (str): Path to the input video to process.

        Return:
            str: The paths to the video output.

        """
        cap = cv2.VideoCapture(video)
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        cap.release()

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            path = tmp.name

        out = cv2.VideoWriter(
            path, cv2.VideoWriter.fourcc(*"mp4v"), fps, (width, height)
        )
        for frame in tqdm(
            self._detection.run(video),
            total=frame_count,
            unit="frames",
            desc="Processing frames",
        ):
            out.write(frame)
        out.release()
        return path

    def _build_blocks(self) -> None:
        with self._demo:
            gr.HTML(self._header_html, show_label=False)
            with gr.Row():
                with gr.Column(scale=1):
                    input_video = gr.File(file_types=["video"], label="Input Video")
                    button = gr.Button("Run PPE Detection", interactive=False)
                with gr.Column(scale=3):
                    output_video = gr.Video(
                        autoplay=True,
                        interactive=False,
                        label="Processed Video",
                    )

            input_video.change(
                fn=self._enable_button, inputs=input_video, outputs=button
            )
            button.click(
                fn=lambda: gr.update(interactive=False), inputs=None, outputs=button
            ).then(fn=self._process_video, inputs=input_video, outputs=output_video)

    def launch(self, *, share: bool = False) -> None:
        """Launch the application.

        Args:
            share (bool): Whether to create a publicly shareable link for
                the demo.

        """
        self._demo.launch(
            favicon_path=self._favicon, allowed_paths=self._logo_paths, share=share
        )
