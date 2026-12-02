Set-Location -LiteralPath $PSScriptRoot
python -m uvicorn canopy.app:app --host 127.0.0.1 --port 8767
