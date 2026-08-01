$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    py -3.11 -m venv (Join-Path $ProjectRoot ".venv")
}

& $Python -m pip install --upgrade pip wheel setuptools
# RTX 50 series cần wheel CUDA mới. Nếu PyTorch đổi kênh wheel, lấy lệnh mới tại pytorch.org.
& $Python -m pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
& $Python -m pip install -e "$($ProjectRoot)[ml,dev]"
& $Python -c "import torch; print('torch=', torch.__version__); print('cuda=', torch.cuda.is_available()); print('gpu=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
