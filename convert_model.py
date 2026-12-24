# convert_model.py
"""Convert a Hugging Face BART checkpoint to CTranslate2's 8-bit format.

    python convert_model.py facebook/bart-large-cnn <output folder>

summarizer.py runs this once, as a separate process, the first time the app
starts. A separate process matters on a small server: converting needs the full
PyTorch model in memory for a few seconds, and all of it is handed back to the
operating system when the process exits.
"""
import os
import shutil
import sys
import tempfile


def convert(model_name: str, output_dir: str):
    from ctranslate2.converters import TransformersConverter

    parent = os.path.dirname(os.path.abspath(output_dir))
    os.makedirs(parent, exist_ok=True)
    # Build in a temporary folder and rename at the end, so a crash half-way
    # never leaves a broken model that looks finished.
    tmp = tempfile.mkdtemp(prefix="convert_", dir=parent)
    try:
        TransformersConverter(
            model_name, load_as_float16=True, low_cpu_mem_usage=True
        ).convert(tmp, quantization="int8", force=True)
        if not os.path.exists(os.path.join(output_dir, "model.bin")):
            shutil.rmtree(output_dir, ignore_errors=True)
            os.replace(tmp, output_dir)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
