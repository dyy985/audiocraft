# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Updated to account for UI changes from https://github.com/rkfg/audiocraft/blob/long/app.py
# also released under the MIT license.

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

from einops import rearrange
import torch
import gradio as gr

from audiocraft.data.audio_utils import convert_audio
from audiocraft.data.audio import audio_write
from audiocraft.models import MusicGen, MultiBandDiffusion


MODEL = None  # Last used model
SPACE_ID = os.environ.get('SPACE_ID', '')
INTERRUPTING = False
MBD = None
# We have to wrap subprocess call to clean a bit the log when using gr.make_waveform
_old_call = sp.call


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


def load_model(version='facebook/musicgen-style'):
    global MODEL
    print("Loading model", version)
    if MODEL is None or MODEL.name != version:
        # Clear PyTorch CUDA cache and delete model
        del MODEL
        torch.cuda.empty_cache()
        MODEL = None  # in case loading would crash
        MODEL = MusicGen.get_pretrained(version)


def load_diffusion():
    global MBD
    if MBD is None:
        print("loading MBD")
        MBD = MultiBandDiffusion.get_mbd_musicgen()


def _do_predictions(texts, melodies, duration, top_k, top_p, temperature, cfg_coef, cfg_coef_beta, eval_q, excerpt_length, progress=False, gradio_progress=None):
    MODEL.set_generation_params(duration=duration, top_k=top_k, top_p=top_p, temperature=temperature, cfg_coef=cfg_coef, cfg_coef_beta=cfg_coef_beta)
    MODEL.set_style_conditioner_params(eval_q=eval_q, excerpt_length=excerpt_length)
    print("new batch", len(texts), texts, [None if m is None else (m[0], m[1].shape) for m in melodies])
    be = time.time()
    processed_melodies = []
    target_sr = 32000
    target_ac = 1
    for melody in melodies:
        if melody is None:
            processed_melodies.append(None)
        else:
            sr, melody = melody[0], torch.from_numpy(melody[1]).to(MODEL.device).float().t()
            if melody.dim() == 1:
                melody = melody[None]
            melody = melody[..., :int(sr * duration)]
            melody = convert_audio(melody, sr, target_sr, target_ac)
            processed_melodies.append(melody)

    try:
        if any(m is not None for m in processed_melodies):
            outputs = MODEL.generate_with_chroma(
                descriptions=texts,
                melody_wavs=processed_melodies,
                melody_sample_rate=target_sr,
                progress=progress,
                return_tokens=USE_DIFFUSION
            )
        else:
            outputs = MODEL.generate(texts, progress=progress, return_tokens=USE_DIFFUSION)
    except RuntimeError as e:
        raise gr.Error("生成失败：" + e.args[0])
    if USE_DIFFUSION:
        if gradio_progress is not None:
            gradio_progress(1, desc='正在进行多频带扩散解码…')
        tokens = outputs[1]
        outputs_diffusion = MBD.tokens_to_wav(tokens)
        outputs = torch.cat([outputs[0], outputs_diffusion], dim=0)
    outputs = outputs.detach().cpu().float()
    pending_videos = []
    out_wavs = []
    for output in outputs:
        with NamedTemporaryFile("wb", suffix=".wav", delete=False) as file:
            audio_write(
                file.name, output, MODEL.sample_rate, strategy="loudness",
                loudness_headroom_db=16, loudness_compressor=True, add_suffix=False)
            pending_videos.append(pool.submit(make_waveform, file.name))
            out_wavs.append(file.name)
            file_cleaner.add(file.name)
    out_videos = [pending_video.result() for pending_video in pending_videos]
    for video in out_videos:
        file_cleaner.add(video)
    print("batch finished", len(texts), time.time() - be)
    print("Tempfiles currently stored: ", len(file_cleaner.files))
    return out_videos, out_wavs


def predict_full(model, model_path, decoder, text, melody, duration, topk, topp, temperature, cfg_coef, double_cfg, cfg_coef_beta, eval_q, excerpt_length, progress=gr.Progress()):
    global INTERRUPTING
    global USE_DIFFUSION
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
    if topk < 0:
        raise gr.Error("Top-k 不能小于 0。")
    if topp < 0:
        raise gr.Error("Top-p 不能小于 0。")
    if eval_q < 1 or eval_q > 6:
        raise gr.Error("量化器数量必须是 1 到 6 之间的整数。")
    if excerpt_length > 4.5:
        raise gr.Error("参考片段不能超过 4.5 秒。")

    topk = int(topk)
    eval_q = int(eval_q)
    if decoder == "MultiBand_Diffusion":
        USE_DIFFUSION = True
        progress(0, desc="正在加载扩散模型…")
        load_diffusion()
    else:
        USE_DIFFUSION = False
    load_model(model)

    if double_cfg != "Yes":
        cfg_coef_beta = None
    max_generated = 0

    def _progress(generated, to_generate):
        nonlocal max_generated
        max_generated = max(generated, max_generated)
        progress((min(max_generated, to_generate), to_generate))
        if INTERRUPTING:
            raise gr.Error("已停止生成。")
    MODEL.set_custom_progress_callback(_progress)

    videos, wavs = _do_predictions(
        [text], [melody], duration, progress=True,
        top_k=topk, top_p=topp, temperature=temperature, cfg_coef=cfg_coef,
        cfg_coef_beta=cfg_coef_beta, eval_q=eval_q, excerpt_length=excerpt_length,
        gradio_progress=progress)
    if USE_DIFFUSION:
        return videos[0], wavs[0], videos[1], wavs[1]
    return videos[0], wavs[0], None, None


def toggle_audio_src(choice):
    if choice == "mic":
        return gr.update(source="microphone", value=None, label="麦克风")
    else:
        return gr.update(source="upload", value=None, label="上传音频")


def toggle_diffusion(choice):
    if choice == "MultiBand_Diffusion":
        return [gr.update(visible=True)] * 2
    else:
        return [gr.update(visible=False)] * 2


def ui_full(launch_kwargs):
    with gr.Blocks(title="MusicGen Style 风格生成") as interface:
        gr.Markdown(
            """
            # MusicGen Style 风格生成

            输入音乐描述，或提供一段参考音频来指定风格。也可以同时使用两种输入。

            [使用文档](https://github.com/facebookresearch/audiocraft/blob/main/docs/MUSICGEN_STYLE.md) · [论文](https://arxiv.org/abs/2407.12563)
            """
        )
        with gr.Row():
            with gr.Column():
                with gr.Row():
                    text = gr.Text(label="文字描述（建议使用英文）", interactive=True)
                    with gr.Column():
                        radio = gr.Radio([("上传文件", "file"), ("麦克风", "mic")], value="file",
                                         label="参考风格音频来源（可选）")
                        melody = gr.Audio(sources=["upload"], type="numpy", label="上传音频",
                                          interactive=True, elem_id="melody-input")
                with gr.Row():
                    submit = gr.Button("开始生成")
                    # Adapted from https://github.com/rkfg/audiocraft/blob/long/app.py, MIT license.
                    _ = gr.Button("停止生成").click(fn=interrupt, queue=False)
                with gr.Row():
                    model = gr.Radio(["facebook/musicgen-style"],
                                     label="模型", value="facebook/musicgen-style", interactive=True)
                    model_path = gr.Text(label="自定义模型路径")
                with gr.Row():
                    decoder = gr.Radio([("默认", "Default"), ("多频带扩散", "MultiBand_Diffusion")],
                                       label="解码器", value="Default", interactive=True)
                with gr.Row():
                    duration = gr.Slider(minimum=1, maximum=120, value=10, label="生成时长（秒）", interactive=True)
                    eval_q = gr.Slider(minimum=1, maximum=6, value=3, step=1, label="风格编码的残差量化器数量（RVQ）", interactive=True)
                with gr.Row():
                    topk = gr.Number(label="Top-k", value=250, interactive=True)
                    topp = gr.Number(label="Top-p", value=0, interactive=True)
                    temperature = gr.Number(label="采样温度", value=1.0, interactive=True)
                    cfg_coef = gr.Number(label="引导系数 α", value=3.0, interactive=True)
                    double_cfg = gr.Radio([("开启", "Yes"), ("关闭", "No")],
                                          label="双重引导（仅在同时提供文字和音频时启用，关闭时 β 无效）", value="Yes", interactive=True)
                    cfg_coef_beta = gr.Number(label="双重引导系数 β", value=5.0, interactive=True)
                    excerpt_length = gr.Number(label="参考片段长度（秒，最长 4.5 秒）", value=3.0, interactive=True)
            with gr.Column():
                output = gr.Video(label="生成的音乐")
                audio_output = gr.Audio(label="生成的音乐（WAV）", type='filepath')
                diffusion_output = gr.Video(label="多频带扩散解码结果")
                audio_diffusion = gr.Audio(label="多频带扩散解码结果（WAV）", type='filepath')
        submit.click(toggle_diffusion, decoder, [diffusion_output, audio_diffusion], queue=False,
                     show_progress=False).then(predict_full, inputs=[model, model_path, decoder, text, melody, duration, topk, topp,
                                                                     temperature, cfg_coef, double_cfg, cfg_coef_beta, eval_q, excerpt_length],
                                               outputs=[output, audio_output, diffusion_output, audio_diffusion])
        radio.change(toggle_audio_src, radio, [melody], queue=False, show_progress=False)

        gr.Examples(
            label="示例（点击填入参数）",
            fn=predict_full,
            examples=[
                [
                    "80s New Wave with synthesizer",
                    "./assets/electronic.mp3",
                    "facebook/musicgen-style",
                    "Default"
                ],
            ],
            inputs=[text, melody, model, decoder],
            outputs=[output]
        )
        gr.Markdown(
            """
            ### 使用说明

            仅使用文字或音频时，建议关闭双重引导，将 α 设为 3。参考片段建议为 1.5 至 4.5 秒，较长的音频会随机截取。

            同时使用文字和音频时，可开启双重引导，从 α = 3、β = 4 开始。想更接近参考风格就调低 β，想更符合文字描述就调高 β。

            默认解码器使用 GAN。选择[多频带扩散](https://arxiv.org/abs/2308.02560)会额外生成一份解码结果，方便比较音质，但需要更多计算时间。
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
