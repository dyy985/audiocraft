# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under thmage license found in the
# LICENSE file in the root directory of this source tree.

import argparse
from concurrent.futures import ProcessPoolExecutor
import logging
import os
from pathlib import Path
import subprocess as sp
import sys
from tempfile import NamedTemporaryFile
import time
import typing as tp
import warnings

import gradio as gr

from audiocraft.data.audio import audio_write
from audiocraft.models import MAGNeT


MODEL = None  # Last used model
SPACE_ID = os.environ.get('SPACE_ID', '')
MAX_BATCH_SIZE = 12
N_REPEATS = 2
INTERRUPTING = False
MBD = None
# We have to wrap subprocess call to clean a bit the log when using gr.make_waveform
_old_call = sp.call

PROD_STRIDE_1 = "prod-stride1 (new!)"


def _call_nostderr(*args, **kwargs):
    # Avoid ffmpeg vomiting on the logs.
    kwargs['stderr'] = sp.DEVNULL
    kwargs['stdout'] = sp.DEVNULL
    _old_call(*args, **kwargs)


sp.call = _call_nostderr
# Preallocating the pool of processes.
pool = ProcessPoolExecutor(4)
pool.__enter__()


def interrupt():
    global INTERRUPTING
    INTERRUPTING = True


class FileCleaner:
    def __init__(self, file_lifetime: float = 3600):
        self.file_lifetime = file_lifetime
        self.files = []

    def add(self, path: tp.Union[str, Path]):
        self._cleanup()
        self.files.append((time.time(), Path(path)))

    def _cleanup(self):
        now = time.time()
        for time_added, path in list(self.files):
            if now - time_added > self.file_lifetime:
                if path.exists():
                    path.unlink()
                self.files.pop(0)
            else:
                break


file_cleaner = FileCleaner()


def make_waveform(*args, **kwargs):
    # Further remove some warnings.
    be = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = gr.make_waveform(*args, **kwargs)
        print("Make a video took", time.time() - be)
        return out


def load_model(version='facebook/magnet-small-10secs'):
    global MODEL
    print("Loading model", version)
    if MODEL is None or MODEL.name != version:
        MODEL = None  # in case loading would crash
        MODEL = MAGNeT.get_pretrained(version)


def _do_predictions(texts, progress=False, gradio_progress=None, **gen_kwargs):
    MODEL.set_generation_params(**gen_kwargs)
    print("new batch", len(texts), texts)
    be = time.time()

    try:
        outputs = MODEL.generate(texts, progress=progress, return_tokens=False)
    except RuntimeError as e:
        raise gr.Error("生成失败：" + e.args[0])
    outputs = outputs.detach().cpu().float()
    pending_videos = []
    out_wavs = []
    for i, output in enumerate(outputs):
        with NamedTemporaryFile("wb", suffix=".wav", delete=False) as file:
            audio_write(
                file.name, output, MODEL.sample_rate, strategy="loudness",
                loudness_headroom_db=16, loudness_compressor=True, add_suffix=False)
            if i == 0:
                pending_videos.append(pool.submit(make_waveform, file.name))
            out_wavs.append(file.name)
            file_cleaner.add(file.name)
    out_videos = [pending_video.result() for pending_video in pending_videos]
    for video in out_videos:
        file_cleaner.add(video)
    print("batch finished", len(texts), time.time() - be)
    print("Tempfiles currently stored: ", len(file_cleaner.files))
    return out_videos, out_wavs


def predict_batched(texts, melodies):
    max_text_length = 512
    texts = [text[:max_text_length] for text in texts]
    load_model('facebook/magnet-small-10secs')
    res = _do_predictions(texts, melodies)
    return res


def predict_full(model, model_path, text, temperature, topp,
                 max_cfg_coef, min_cfg_coef,
                 decoding_steps1, decoding_steps2, decoding_steps3, decoding_steps4,
                 span_score,
                 progress=gr.Progress()):
    global INTERRUPTING
    INTERRUPTING = False
    progress(0, desc="正在加载模型…")
    model_path = model_path.strip()
    if model_path:
        if not Path(model_path).exists():
            raise gr.Error(f"模型路径 {model_path} 不存在。")
        if not Path(model_path).is_dir():
            raise gr.Error(f"模型目录 {model_path} 必须包含以下文件："
                           "state_dict.bin 和 compression_state_dict_.bin。")
        model = model_path
    if temperature < 0:
        raise gr.Error("采样温度不能小于 0。")

    load_model(model)

    max_generated = 0

    def _progress(generated, to_generate):
        nonlocal max_generated
        max_generated = max(generated, max_generated)
        progress((min(max_generated, to_generate), to_generate))
        if INTERRUPTING:
            raise gr.Error("已停止生成。")
    MODEL.set_custom_progress_callback(_progress)

    videos, wavs = _do_predictions(
        [text] * N_REPEATS, progress=True,
        temperature=temperature, top_p=topp,
        max_cfg_coef=max_cfg_coef, min_cfg_coef=min_cfg_coef,
        decoding_steps=[decoding_steps1, decoding_steps2, decoding_steps3, decoding_steps4],
        span_arrangement='stride1' if (span_score == PROD_STRIDE_1) else 'nonoverlap',
        gradio_progress=progress)

    outputs_ = [videos[0]] + [wav for wav in wavs]
    return tuple(outputs_)

def ui_full(launch_kwargs):
    with gr.Blocks(title="MAGNeT 音乐与音效生成") as interface:
        gr.Markdown(
            """
            # MAGNeT 音乐与音效生成

            选择音乐或音效模型，描述想听到的声音，再点击“开始生成”。

            [使用文档](https://github.com/facebookresearch/audiocraft/blob/main/docs/MAGNET.md) · [论文](https://huggingface.co/papers/2401.04577)
            """
        )
        with gr.Row():
            with gr.Column():
                with gr.Row():
                    text = gr.Text(label="文字描述（建议使用英文）", value="80s electronic track with melodic synthesizers, catchy beat and groovy bass", interactive=True)
                with gr.Row():
                    submit = gr.Button("开始生成")
                    # Adapted from https://github.com/rkfg/audiocraft/blob/long/app.py, MIT license.
                    _ = gr.Button("停止生成").click(fn=interrupt, queue=False)
                with gr.Row():
                    model = gr.Radio(['facebook/magnet-small-10secs', 'facebook/magnet-medium-10secs',
                                      'facebook/magnet-small-30secs', 'facebook/magnet-medium-30secs',
                                      'facebook/audio-magnet-small', 'facebook/audio-magnet-medium'],
                                     label="模型", value='facebook/magnet-small-10secs', interactive=True)
                    model_path = gr.Text(label="自定义模型路径")
                with gr.Row():
                    span_score = gr.Radio([("最大值（无重叠）", "max-nonoverlap"), ("乘积（步长 1）", PROD_STRIDE_1)],
                                       label="片段评分方式", value=PROD_STRIDE_1, interactive=True)
                with gr.Row():
                    decoding_steps1 = gr.Number(label="第 1 阶段解码步数", value=20, interactive=True)
                    decoding_steps2 = gr.Number(label="第 2 阶段解码步数", value=10, interactive=True)
                    decoding_steps3 = gr.Number(label="第 3 阶段解码步数", value=10, interactive=True)
                    decoding_steps4 = gr.Number(label="第 4 阶段解码步数", value=10, interactive=True)
                with gr.Row():
                    temperature = gr.Number(label="采样温度", value=3.0, step=0.25, minimum=0, interactive=True)
                    topp = gr.Number(label="Top-p", value=0.9, step=0.1, minimum=0, maximum=1, interactive=True)
                    max_cfg_coef = gr.Number(label="最大引导系数（CFG）", value=10.0, minimum=0, interactive=True)
                    min_cfg_coef = gr.Number(label="最小引导系数（CFG）", value=1.0, minimum=0, interactive=True)
            with gr.Column():
                output = gr.Video(label="生成音频 · 版本 1")
                audio_outputs = [gr.Audio(label=f"生成音频 · 版本 {i+1}", type='filepath') for i in range(N_REPEATS)]
        submit.click(fn=predict_full,
                        inputs=[model, model_path, text,
                                    temperature, topp,
                                    max_cfg_coef, min_cfg_coef,
                                    decoding_steps1, decoding_steps2, decoding_steps3, decoding_steps4,
                                    span_score],
                                    outputs=[output] + [o for o in audio_outputs])
        gr.Examples(
            label="示例（点击填入参数）",
            fn=predict_full,
            examples=[
                [
                    "80s electronic track with melodic synthesizers, catchy beat and groovy bass",
                    'facebook/magnet-small-10secs',
                    20, 3.0, 0.9, 10.0,
                ],
                [
                    "80s electronic track with melodic synthesizers, catchy beat and groovy bass. 170 bpm",
                    'facebook/magnet-small-10secs',
                    20, 3.0, 0.9, 10.0,
                ],
                [
                    "Earthy tones, environmentally conscious, ukulele-infused, harmonic, breezy, easygoing, organic instrumentation, gentle grooves",
                    'facebook/magnet-medium-10secs',
                    20, 3.0, 0.9, 10.0,
                ],
                [   "Funky groove with electric piano playing blue chords rhythmically",
                    'facebook/magnet-medium-10secs',
                    20, 3.0, 0.9, 10.0,
                ],
                [
                    "Rock with saturated guitars, a heavy bass line and crazy drum break and fills.",
                    'facebook/magnet-small-30secs',
                    60, 3.0, 0.9, 10.0,
                ],
                [   "A grand orchestral arrangement with thunderous percussion, epic brass fanfares, and soaring strings, creating a cinematic atmosphere fit for a heroic battle",
                    'facebook/magnet-medium-30secs',
                    60, 3.0, 0.9, 10.0,
                ],
                [   "Seagulls squawking as ocean waves crash while wind blows heavily into a microphone.",
                    'facebook/audio-magnet-small',
                    20, 3.5, 0.8, 20.0,
                ],
                [   "A toilet flushing as music is playing and a man is singing in the distance.",
                    'facebook/audio-magnet-medium',
                    20, 3.5, 0.8, 20.0,
                ],
            ],

            inputs=[text, model, decoding_steps1, temperature, topp, max_cfg_coef],
            outputs=[output]
        )

        gr.Markdown(
            """
            ### 使用说明

            **生成音乐**时，选择 magnet 系列。名称中的 10secs 和 30secs 表示生成时长。建议写明乐器、节奏和用途。

            **生成音效**时，选择 audio-magnet 系列。可以描述声音的来源、环境和发生顺序，例如一辆汽车从远处驶来，随后鸣笛。
            """
        )

        interface.queue().launch(**launch_kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--listen',
        type=str,
        default='0.0.0.0' if 'SPACE_ID' in os.environ else '127.0.0.1',
        help='IP to listen on for connections to Gradio',
    )
    parser.add_argument(
        '--username', type=str, default='', help='Username for authentication'
    )
    parser.add_argument(
        '--password', type=str, default='', help='Password for authentication'
    )
    parser.add_argument(
        '--server_port',
        type=int,
        default=0,
        help='Port to run the server listener on',
    )
    parser.add_argument(
        '--inbrowser', action='store_true', help='Open in browser'
    )
    parser.add_argument(
        '--share', action='store_true', help='Share the gradio UI'
    )

    args = parser.parse_args()

    launch_kwargs = {}
    launch_kwargs['server_name'] = args.listen

    if args.username and args.password:
        launch_kwargs['auth'] = (args.username, args.password)
    if args.server_port:
        launch_kwargs['server_port'] = args.server_port
    if args.inbrowser:
        launch_kwargs['inbrowser'] = args.inbrowser
    if args.share:
        launch_kwargs['share'] = args.share

    logging.basicConfig(level=logging.INFO, stream=sys.stderr)

    # Show the interface
    ui_full(launch_kwargs)
