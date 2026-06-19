# WearGait-PD Data Download Instructions

This guide explains how to access and download the WearGait-PD data using the
local `synapse.py` script.

## 1. Create a Synapse Account and Request Access

1. Open the dataset page: https://doi.org/10.7303/syn52540892
2. Sign in or create an account when prompted.
3. Complete any required data-use agreement steps on Synapse.
4. Wait until your access request is approved.

Note: You must have approved access, otherwise the download script will fail
with permission errors.

## 2. Generate a Synapse Personal Access Token

1. Sign in to Synapse (https://www.synapse.org/).
2. Open your profile/settings menu.
3. Go to the Personal Access Tokens section.
4. Create a new token.
5. Copy the token value immediately and store it securely (password manager
   recommended).

Important:
- Treat this token like a password.
- Do not commit it to Git or share it.

## 3. Set Up a Python Virtual Environment

From the project root, create and activate a virtual environment.

PowerShell (Windows):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks activation, run this once in the current shell and try
again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

bash/zsh (macOS/Linux):

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
```

If your environment is already created, only activate it:

PowerShell (Windows):

```powershell
.\venv\Scripts\Activate.ps1
```

bash/zsh (macOS/Linux):

```bash
source venv/bin/activate
```

## 4. Install Dependencies

The `synapse.py` script imports:
- `synapseclient`
- `synapseutils`

The `convert_to_parquet.py` script imports:
- `pandas`
- a parquet engine such as `pyarrow`

Install with:

```bash
python -m pip install synapseclient pandas pyarrow
```

(`synapseutils` is included in `synapseclient`.)

## 5. Install a Jupyter Kernel in the Virtual Environment (Optional)

If you want to run notebooks (for example, `visualize_data.ipynb`) using this
project's `venv`, install and register an IPython kernel from the activated
environment.

Install kernel support:

```bash
python -m pip install ipykernel
```

Register the kernel:

```bash
python -m ipykernel install --user --name modelling-and-mr-venv --display-name "Python (modelling-and-mr-venv)"
```

Then, in VS Code, open the notebook and select the kernel named
`Python (modelling-and-mr-venv)`.

If you need to remove and recreate it later:

```bash
jupyter kernelspec uninstall modelling-and-mr-venv
```

## 6. Configure and Run the Download Script

1. Open `synapse.py`.
2. Replace the placeholder token:

```python
syn.login(authToken="TOKEN")
```

with your actual token value.

3. Run the script from the `data` folder:

```bash
python synapse.py
```

The script currently syncs Synapse entity `syn55052683` into the local `data`
directory.

## 7. Convert Downloaded CSV Files to Parquet (Optional)

After downloading, you can reduce disk usage by converting all CSV files under
`data` into Parquet files.

Run from the `data` folder:

```bash
python convert_to_parquet.py
```

What this script does:
- Recursively finds `*.csv` files under `data`.
- Writes each file as `*.parquet` in the same folder.
- Removes the original CSV file after successful conversion.

## Optional: Safer Token Handling

Instead of hardcoding the token, store it in an environment variable and read
it in the script:

PowerShell (Windows):

```powershell
$env:SYNAPSE_TOKEN="your_token_here"
python synapse.py
```

bash/zsh (macOS/Linux):

```bash
export SYNAPSE_TOKEN="your_token_here"
python synapse.py
```

Then in `synapse.py`:

```python
syn.login(authToken=os.environ["SYNAPSE_TOKEN"])
```

