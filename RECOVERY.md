# Handling-Imbalanced-Dataset-Using-Resampling-Technique recovery

Two notebooks compare models trained on imbalanced diabetes observations and resampled data, including SMOTE.

## Source record for 2026-12-23

[Handling-Imbalanced-Dataset-Using-Resampling-Technique](https://github.com/Rohitk69992/Handling-Imbalanced-Dataset-Using-Resampling-Technique) on `main` at `fe128f275dc56e154cc3913073d7216c4c2b1904` is the inspected source before this guide. Source date 2026-10-07T17:16:24+05:30. A commit identifies source, not a last known passing build.

The audit used the remote tree. A corresponding working Git checkout was not verified. Private runtime settings and local-only progress remain unknown.

## Fresh Windows checkout

Install Git for Windows and PowerShell. Authenticate with an authorized account using Git Credential Manager. Install Python with the Windows launcher. Use 3.11 as a reconstruction baseline unless the project manifest specifies otherwise. Start in a new parent directory. Review storage and network requirements before fetching a full clone. Stop after any failed command.

```powershell
$source = "fe128f275dc56e154cc3913073d7216c4c2b1904"
git clone --branch main https://github.com/Rohitk69992/Handling-Imbalanced-Dataset-Using-Resampling-Technique.git Handling-Imbalanced-Dataset-Using-Resampling-Technique
if ($LASTEXITCODE) { throw "Clone failed" }
Set-Location Handling-Imbalanced-Dataset-Using-Resampling-Technique
git switch -c recovery-$($source.Substring(0,8)) $source
if ($LASTEXITCODE -or (git rev-parse HEAD) -ne $source) { throw "Source check failed" }
git status --short
```

## Dependencies and private inputs

GitHub language inventory includes Jupyter Notebook. No complete version lock was identified. Do not commit recovered settings or data. Use a separate encrypted store for irreplaceable inputs. No external backup ID or validated restore was established.

Use diabetes.csv at the project root. Check paths in both notebooks, pin an isolated environment after the first successful run and preserve executed notebooks and split definitions. No package lock or resumable checkpoint was identified. Run cells individually, checking that only training rows enter resampling.

## Rebuild the environment

Work in a new checkout. Review package scripts before installation. Use the same PowerShell session for the checks below.

```powershell
py -3.11 -m venv .recovery-venv
. .\.recovery-venv\Scripts\Activate.ps1
python -m pip install numpy pandas scikit-learn imbalanced-learn matplotlib seaborn jupyter
```

## Checks and startup

Run checks first.

```powershell
python -m pip check
Get-FileHash diabetes.csv
```

Continue with the following commands after resolving the prerequisites above.

```powershell
python -m jupyter notebook main.ipynb
```

## Next development task

Open SMOTE.ipynb on the same untouched holdout and record class counts, recall and precision alongside the baseline.

## Verification and troubleshooting

PARTIALLY VERIFIED. The default branch, source object, tracked paths and available implementation were inspected. Runtime behavior and the last fully working state are unverified. All other installation, service, data recovery and test steps are DOCUMENTED BUT NOT EXECUTED. If a file is missing, compare git ls-tree -r --name-only HEAD with the expected path and check the private manifest. On version conflicts, compare the active runtime and dependency pins before changing any lockfile. Preserve the failing copy and diagnostic output privately.
