# Uso: . .\activar.ps1   (con el punto delante)
$P = $PSScriptRoot
$env:Path = "$P\herramientas\uv;$env:Path"
$env:UV_PYTHON_INSTALL_DIR = "$P\herramientas\python"
$env:UV_PYTHON_BIN_DIR = "$P\herramientas\bin"
$env:UV_CACHE_DIR = "$P\herramientas\cache"
$env:HF_HOME = "$P\herramientas\huggingface"
& "$P\.venv\Scripts\Activate.ps1"
Write-Host "Entorno del proyecto activado" -ForegroundColor Green
