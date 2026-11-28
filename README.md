# Democracy-AI-
Hickathon Project

The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center

## Public web demonstration

The [Beyond Congress interface](web/dist/index.html) publishes synthetic values only. Its software and accompanying web documentation are covered by the scoped [MIT licence](web/dist/LICENSE.txt); this does not license competition data, third-party material, the legacy EDA report or the rest of the repository.

The deployment validates an explicit web-asset allowlist and the reviewed synthetic generator before packaging. Real data imports are disabled.
`hickathon-eda.html` is retained unchanged in this repository and excluded from the web deployment package. Its existing public visibility and permission to publish its real-data figures still need separate review.
See [web publication instructions](web/README.md) for the competition rules and deployment checks.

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
