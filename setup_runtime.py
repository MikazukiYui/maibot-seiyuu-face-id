"""Explicit, cross-platform installation into this plugin's isolated data directory."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen
import venv
import zipfile

from path_utils import DATA_ENV, initialize

MODEL_FILES = {
    'buffalo_l': ('det_10g.onnx', 'w600k_r50.onnx'),
    'buffalo_s': ('det_500m.onnx', 'w600k_mbf.onnx'),
}


def run(*args):
    subprocess.run([str(x) for x in args], check=True,
                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)


def install_models(data: Path, model: str):
    destination = data / 'models' / model
    destination.mkdir(parents=True, exist_ok=True)
    missing = [n for n in MODEL_FILES[model] if not (destination / n).is_file()]
    if not missing:
        return
    url = f'https://github.com/deepinsight/insightface/releases/download/v0.7/{model}.zip'
    with tempfile.TemporaryDirectory(dir=data) as temporary:
        archive = Path(temporary) / 'models.zip'
        with urlopen(url, timeout=45) as response, archive.open('wb') as stream:
            total = 0
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > 350 * 1024 * 1024:
                    raise ValueError('模型压缩包超过 350MB 限制')
                stream.write(chunk)
        with zipfile.ZipFile(archive) as bundle:
            for name in missing:
                candidates = [i for i in bundle.infolist() if Path(i.filename).name == name]
                if len(candidates) != 1 or not 0 < candidates[0].file_size <= 300 * 1024 * 1024:
                    raise ValueError('官方压缩包中的模型文件无效：' + name)
                staging = Path(temporary) / name
                with bundle.open(candidates[0]) as source, staging.open('wb') as output:
                    shutil.copyfileobj(source, output)
                if not (destination / name).exists():
                    os.replace(staging, destination / name)


def main():
    parser = argparse.ArgumentParser(description='安装独立人脸推理环境；不向 MaiBot 主环境安装重型依赖')
    parser.add_argument('--provider', choices=['auto', 'cpu', 'directml', 'cuda'], default='auto')
    parser.add_argument('--model', choices=list(MODEL_FILES), default='buffalo_l')
    parser.add_argument('--data-dir', type=Path, help='可选；默认按插件 ID 解析独立数据目录')
    parser.add_argument('--download-models', action='store_true', help='从 InsightFace 官方 Release 下载权重；预训练模型仅限其许可范围')
    args = parser.parse_args()
    if args.data_dir:
        os.environ[DATA_ENV] = str(args.data_dir.resolve())
    data = initialize()
    runtime = data / 'runtime'
    python = runtime / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if not python.is_file():
        venv.EnvBuilder(with_pip=True).create(runtime)
    run(python, '-m', 'pip', 'install', '--disable-pip-version-check', '-r', Path(__file__).with_name('requirements-worker.txt'))
    # InsightFace depends on the GUI OpenCV distribution. Replace it explicitly
    # so a Linux server does not need libGL/desktop libraries or two cv2 wheels.
    run(python, '-m', 'pip', 'uninstall', '-y', 'opencv-python', 'opencv-python-headless')
    run(python, '-m', 'pip', 'install', 'opencv-python-headless>=4.10,<5')
    provider = args.provider
    if provider == 'auto':
        provider = 'directml' if os.name == 'nt' else 'cpu'
    if provider == 'directml' and os.name != 'nt':
        raise ValueError('DirectML 仅支持 Windows；Linux 请用 cpu 或配置合适的 cuda 环境')
    run(python, '-m', 'pip', 'uninstall', '-y', 'onnxruntime', 'onnxruntime-directml', 'onnxruntime-gpu')
    package = {'cpu':'onnxruntime', 'directml':'onnxruntime-directml', 'cuda':'onnxruntime-gpu'}[provider]
    try:
        run(python, '-m', 'pip', 'install', package + '>=1.20,<2')
    except subprocess.CalledProcessError:
        if provider == 'cpu':
            raise
        run(python, '-m', 'pip', 'uninstall', '-y', 'onnxruntime', 'onnxruntime-directml', 'onnxruntime-gpu')
        run(python, '-m', 'pip', 'install', 'onnxruntime>=1.20,<2')
        print('所选 GPU 包不可用，独立运行环境已回退为 CPU。')
    if args.download_models:
        install_models(data, args.model)
    run(python, '-c', 'import onnxruntime as ort; print(ort.get_available_providers())')
    print('推理环境：', python)
    print('数据目录：', data)
    print('未下载或手动导入权重时，请先准备 models/<model>/ 下的检测与识别 ONNX 文件。')
    print('完成后重新启用插件，设置群白名单，导入有权使用的参考图并增量建库。')


if __name__ == '__main__':
    main()
