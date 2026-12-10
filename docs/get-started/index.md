# Get started

You will install Lune, download its models, and check that the machine is ready. The next page
runs each part on its own, then the whole agent.

## What you need

Lune runs on Linux only for now.

| Need | Why |
|---|---|
| An NVIDIA GPU with 24 GB of VRAM | The LLM, speech and vision models share it. Lune was built on an RTX 4090. |
| 64 GB of RAM | Some of the LLM's layers stay in system RAM. |
| NVIDIA driver 580 or newer | CUDA 13. The CUDA libraries the Python packages need come with it. |
| `llama-server`, built with CUDA | Serves the LLM. See [llama.cpp's build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md). |
| [uv](https://docs.astral.sh/uv/) and `ffmpeg` | Python environment and media handling. |
| A microphone, speakers and a webcam | The default profile uses a reSpeaker XVF3800 array and a Logitech C920. |

!!! tip "No big GPU?"

    The vision parts and the simulation run on a 6 GB laptop GPU, without the depth model and
    the active speaker. For the dialogue, any
    OpenAI-compatible server works: point `llm.base_url` in `config/default/runtime.yaml` at it.
    Another model is a configuration change, not a code change.

## Install

```bash
git clone https://github.com/lokiledev/robot-voice-agent
cd robot-voice-agent
uv sync
```

Set `llm_server.executable` in `config/default/runtime.yaml` to your `llama-server`.

## Download the models

About 24 GB in all.

```bash
hf download unsloth/Qwen3.5-35B-A3B-GGUF Qwen3.5-35B-A3B-Q4_K_M.gguf
hf download istupakov/parakeet-tdt-0.6b-v2-onnx --exclude "*.int8.onnx"
hf download pipecat-ai/smart-turn-v3 smart-turn-v3.2-cpu.onnx
mkdir -p ~/.cache/robot-voice-agent/kokoro && cd ~/.cache/robot-voice-agent/kokoro
curl -LO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
curl -LO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
```

The voice activity and face models, MediaMTX and the simulated robot's description download
themselves on first use. The TensorRT engines are built on first use too and cached in
`~/.cache/robot-voice-agent/tensorrt`. Count about a minute for Parakeet and about 7 minutes for
the vision models, once.

## Pick how it hears

Lune must not hear itself. How you prevent it depends on your audio gear.

=== "reSpeaker XVF3800 (default)"

    The array cancels the echo on its chip, against what it plays from its own jack. Flash
    Seeed's 48 kHz firmware once, through the USB-C port next to the jack, or the voice sounds
    muffled:

    ```bash
    sudo dfu-util -R -e -a 1 -D respeaker_xvf3800_usb_dfu_firmware_v2.1.1_48k2ch.bin
    ```

    The array also tells where it hears speech from. Let your user ask it over USB:

    ```bash
    sudo cp config/udev/70-respeaker-xvf3800.rules /etc/udev/rules.d/
    sudo udevadm control --reload && sudo udevadm trigger
    ```

=== "Another microphone, with speakers"

    PipeWire's WebRTC echo canceller does it. Set `audio.input_device` to `rva_ec_source` and
    `audio.output_device` to `rva_ec_sink` in `runtime.yaml`, then:

    ```bash
    mkdir -p ~/.config/pipewire/pipewire.conf.d
    cp config/pipewire/60-rva-echo-cancel.conf ~/.config/pipewire/pipewire.conf.d/
    systemctl --user restart pipewire pipewire-pulse wireplumber
    ```

    Without the array, set `doa: null`.

=== "Headphones"

    No echo to cancel. Set `audio.input_device` and `audio.output_device` to `null` in
    `runtime.yaml` to use the system defaults, and `doa: null`.

## Check it

```bash
uv run pytest
```

Tests that need model weights, a GPU or a sound device are skipped by default.

[Next: run each part on its own :octicons-arrow-right-24:](first-conversation.md){ .md-button .md-button--primary }
