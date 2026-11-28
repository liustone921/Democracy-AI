# Democracy-AI-
Hickathon Project

## Python 3.11 environment

Run these commands in PowerShell from the `Democracy-AI` directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirement.txt
python -m jupyterlab
```

If PowerShell blocks activation, use the environment directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirement.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

In VS Code, select `.venv\Scripts\python.exe` as the Python interpreter and
notebook kernel. Verify the interpreter with `python --version` after activation.

The local `.venv` directory is excluded from Git. Each team member should create
their own environment and install `requirement.txt`.
