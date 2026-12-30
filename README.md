# Industrial Safety & Compliance Auditor

> A charger is hanging loose above a warehouse aisle.

When I report something like this, I want to know what could go wrong, what I can do next and what someone still needs to check. I built this walkthrough so you can follow one report from the first observation to the evidence behind the answer.

**Try the report above.** Follow the [Windows setup](#start-with-the-notebook) or the [Linux and macOS setup](#linux-and-macos-cpu-quickstart). Paste the sentence into the editable incident cell in [main.ipynb](main.ipynb) and run it. For a smaller install, use the [terminal walkthrough](#prefer-the-terminal).

Look for **REVIEW**. The program flags possible movement and cable damage, asks how the charger is secured and brings back passages to check. The report leaves the equipment type and installation details open. A search result alone cannot settle whether a rule applies.

## How much does it decide?

I ran the same investigator with the optional model off on the [1,000 synthetic yard records](daily_yard_log.csv). It flagged **53**, cleared **22** and left **925 for review**. That means it made a decision on 7.5% of the records.

- Of the 144 marked violations, it flagged 53 and sent 91 to review.
- The expected section matched on 53 of 53 correct flags, up from 50 of 52. Three records shared the same description about electrical work without protective equipment.
- There are only 72 distinct incident descriptions. This checks how the software handles familiar examples. Field accuracy remains unmeasured.

[Reproduce the counts and see what changed](docs/DECISION_REPLAY.md) | [Follow a camera cue into review](#from-a-camera-cue-to-review) | [See earlier experiments](#earlier-experiments)

## Start with the notebook

Before publishing changes or reports, follow the [publication privacy checks](docs/PUBLICATION_PRIVACY.md). They help keep credentials, private reviews, personal paths, and saved notebook outputs out of shared files. Independent evaluation and model promotion keep their own approval gates.

I want someone new to this project to be able to open it, try an incident, and see why it returned that result. [main.ipynb](main.ipynb) walks through the actual backend, with explanations beside the code. You can try it with just the steps here.

The default notebook runs on the CPU. It does not need a GPU, Ollama, a camera, a model download, or an account. It does not train or change learning memory. You need internet access for the initial repository and package downloads. After setup, the walkthrough runs locally without model requests.

Here is what we have actually checked:

| Device or workflow | Current support |
| --- | --- |
| Windows CPU walkthrough and notebook | Covered by automated checks with Python 3.14; the commands below support PowerShell 5.1. |
| Linux CPU walkthrough and notebook | Covered by automated checks on Ubuntu with Python 3.11. |
| macOS CPU walkthrough and notebook | A terminal recipe is provided below; macOS is not currently tested in CI. |
| QLoRA training | Requires a compatible NVIDIA GPU, driver, CUDA-enabled PyTorch, and enough GPU memory. CPU, Apple GPU/MPS, and AMD/ROCm training are not implemented by this trainer. |

The steps numbered below are for Windows. On Linux or macOS, use the [CPU quickstart](#linux-and-macos-cpu-quickstart). A passing CPU walkthrough does not verify a device's training stack.

### 1. Check Git and Python

Install [Git](https://git-scm.com/downloads) and [Python](https://www.python.org/downloads/) if needed, then open a new PowerShell window. Run:

```powershell
$ErrorActionPreference = 'Stop'
git --version
if ($LASTEXITCODE -ne 0) { throw 'Git is unavailable. Stop and fix that first.' }
python --version
if ($LASTEXITCODE -ne 0) { throw 'Python is unavailable. Stop and fix that first.' }
```

Both commands should print a version. Use Python 3.11 or newer; automated checks cover Python 3.11 on Linux and 3.14 on Windows. If Windows does not recognize `python`, try `py --version`. If that works, replace bare `python` commands below with `py`; keep the explicit `.venv` interpreter paths as written. Otherwise, finish installing Python and reopen PowerShell before continuing.

### 2. Install and open the notebook

Choose **one** checkout option first. Run these blocks in PowerShell, not inside a notebook cell. A failed clone must not send the next commands into an older checkout. The selection below sets `SafetyProjectRoot`; repeat it when opening a new terminal.

**Recommended: fresh public clone.** This block chooses a folder named `Industrial_Safety_Agent_Public` under your Windows user folder and prints its full path. You do not need to enter your name or guess a destination. If you want another location, change only the `$destination` assignment to a full path for a new folder outside your development checkout. Existing folders are never replaced.

```powershell
$global:SafetyProjectRoot = $null
& {
    $ErrorActionPreference = 'Stop'
    $destination = Join-Path $env:USERPROFILE 'Industrial_Safety_Agent_Public'
    if (-not [System.IO.Path]::IsPathRooted($destination)) { throw 'Use a full path.' }
    Write-Host "Public checkout folder: $destination"
    if (Test-Path -LiteralPath $destination) { throw "That folder already exists: $destination. Select that public checkout below, or choose a new destination. Nothing was replaced." }
    git clone https://github.com/SamsonMortensen/Industrial_Safety_Agent.git $destination
    if ($LASTEXITCODE -ne 0) { throw 'Clone failed. No checkout was selected; stop here.' }
    Set-Location -LiteralPath $destination
    python -B code/check_public_checkout.py
    if ($LASTEXITCODE -ne 0) { throw 'Public checkout validation failed. Stop before installing anything.' }
    $global:SafetyProjectRoot = (Get-Location).Path
}
```

**Already have a public clone?** Use this option instead. Paste the full path to the project directory itself, which the default setup names `Industrial_Safety_Agent_Public`. A Windows user folder or a Documents folder alone is not the checkout. If a separate public folder was prepared for you, select that exact folder; do not select your older development build just because its name looks familiar.

The check below rejects a checkout with changed source or additional Python modules in `code` or `tests`, including ignored development files. It checks local source consistency, not whether GitHub has a newer revision. It does not delete files, reset Git, read private model/review directories, or install packages. An older checkout without this check needs a fresh clone for this path. Your development checkout stays available for its own workflow.

```powershell
$global:SafetyProjectRoot = $null
& {
    $ErrorActionPreference = 'Stop'
    $existing = Read-Host 'Full path to the EXISTING public checkout'
    Set-Location -LiteralPath $existing
    if (-not (Test-Path -LiteralPath '.\requirements.txt') -or -not (Test-Path -LiteralPath '.\code\showcase.py')) { throw 'This is not the project root. Stop and select the correct folder.' }
    if (-not (Test-Path -LiteralPath '.\code\check_public_checkout.py')) { throw 'This checkout lacks the public setup check. Use the fresh public clone above; keep the old build intact.' }
    git ls-files --error-unmatch -- code/check_public_checkout.py > $null
    if ($LASTEXITCODE -ne 0) { throw 'The public setup check is not tracked in this checkout. Use a fresh public clone.' }
    python -B code/check_public_checkout.py
    if ($LASTEXITCODE -ne 0) { throw 'Public checkout validation failed. Stop before installing anything.' }
    $global:SafetyProjectRoot = (Get-Location).Path
}
```

After that selection succeeds, install and open the notebook. These blocks work in Windows PowerShell 5.1: `$ErrorActionPreference` handles PowerShell errors, while each `$LASTEXITCODE` check stops a failed external program before the next step. Keep the surrounding `& { ... }` when copying a block.

```powershell
& {
    $ErrorActionPreference = 'Stop'
    if (-not $SafetyProjectRoot -or (Get-Location).Path -ne $SafetyProjectRoot) { throw 'Select a checkout above before installing anything.' }
    python -B code/check_public_checkout.py
    if ($LASTEXITCODE -ne 0) { throw 'Public checkout validation failed. Stop before installing anything.' }
    if (-not (Test-Path -LiteralPath '.\.venv\Scripts\python.exe')) {
        python -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed.' }
    }
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Package installation failed. Do not continue to the notebook.' }
    .\.venv\Scripts\python.exe -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Resolve the dependency conflicts first.' }
    .\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name industrial-safety --display-name "Industrial Safety (.venv)"
    if ($LASTEXITCODE -ne 0) { throw 'Kernel registration failed.' }
    .\.venv\Scripts\python.exe -m notebook main.ipynb --ip=127.0.0.1
    if ($LASTEXITCODE -ne 0) { throw 'The notebook server did not finish successfully.' }
}
```

The package installation may take a few minutes. `Requirement already satisfied` is normal. `pip check` should report `No broken requirements found`. The kernel command connects this notebook to the same Python environment that received the packages; no environment activation is needed. Use the full `.\.venv\Scripts\python.exe -m pip` command whenever working on this environment. Bare `pip` can install into your user-wide Python instead; a successful install there does not repair this `.venv`.

Linux and macOS use a different shell; follow the complete [CPU quickstart](#linux-and-macos-cpu-quickstart) below instead of copying these PowerShell blocks.

### 3. Run the cells and try an incident

The notebook opens in your browser, served by your own computer. If it does not open automatically, use the local URL printed in the terminal. Keep that terminal open while working, and do not share its access token.

Select the **Industrial Safety (.venv)** kernel. Click the first code cell and press **Shift+Enter**, then continue down the notebook. **Run > Run All Cells** also works. The first cell should print `Setup ready`; later cells show example decisions, retrieved text, an editable incident, a small live benchmark, and clearly labeled earlier results. An asterisk beside a cell means it is running.

You do not need to run every script in this README to try the project. The notebook is the beginner path. Optional local models and training are separate workflows under [Advanced scripts and validation](docs/SETUP_AND_EXPERIMENTS.md#advanced-scripts-and-validation).

Jupyter can save your edits and outputs in the notebook. Avoid personal information, and clear your incident text and outputs before sharing a copy. To finish, shut down the kernel, then press **Ctrl+C** in the server terminal and confirm if asked.

### If something stops

- **`git` or `python` is not recognized:** finish installing it, reopen PowerShell, and repeat the version checks.
- **The destination folder already exists or cloning failed:** stop. The fresh-clone block prints its destination. Select that public folder with the existing-checkout option, or change `$destination` to a new folder. Do not substitute your development folder, delete it, or create a nested clone inside it.
- **`requirements.txt` or `main.ipynb` is not found:** check that the terminal is in the repository folder.
- **A notebook reports a missing module:** install `requirements.txt` with the exact project Python command above, repeat the kernel registration, and restart the notebook with **Industrial Safety (.venv)** selected. Bare `pip` may install into a different environment.
- **Local tests ask for `torch`, `streamlit`, `scipy` or `sklearn`:** the published CPU walkthrough does not need those packages. This usually means extra development tests are being discovered. Check the selected folder before installing anything else. The public checkout check should stop this mixture before installation or tests.
- **`json/regulations.json` differs from the named reproduction:** the saved comparison expects its frozen input. Use an unchanged public checkout to reproduce it; do not edit expected hashes or replace your development data to force a pass.
- **A cell refers to a name that is not defined:** restart the kernel and run the cells from the top.
- **You only installed `requirements-showcase.txt`:** that installs the CLI-only dependencies. Install `requirements.txt` before opening the notebook or running the full public validation checks.

### Linux and macOS CPU quickstart

Install Git and Python 3.11 or a newer version compatible with the dependencies. Ubuntu with Python 3.11 is the Linux CI configuration; this macOS recipe has not been CI-tested. Use a terminal running bash, zsh, or a POSIX-compatible shell. No PyTorch or GPU packages are needed for this path.

Enter the full path to either an existing public checkout or a new folder outside any existing checkout. Do not enter quotes around the path. The block reuses an existing checkout and only clones when the destination is absent. Keep the surrounding parentheses: they stop the dependent commands on failure without closing your terminal.

```sh
(
    set -eu
    git --version
    python3 -c 'import sys; print(sys.version); assert sys.version_info >= (3, 11), "Python 3.11 or newer is required"'
    printf 'Full checkout path (existing or new): '
    IFS= read -r safety_project
    case "$safety_project" in
        /*) ;;
        *) printf '%s\n' 'Use a full path beginning with /.' >&2; exit 1 ;;
    esac
    if [ -e "$safety_project" ]; then
        cd "$safety_project"
        if [ ! -e .git ] || [ ! -f requirements.txt ] || [ ! -f code/showcase.py ]; then
            printf '%s\n' 'That folder is not the project root. Stop and select the checkout.' >&2
            exit 1
        fi
        git rev-parse --show-toplevel
    else
        git clone https://github.com/SamsonMortensen/Industrial_Safety_Agent.git "$safety_project"
        cd "$safety_project"
    fi
    if [ ! -f code/check_public_checkout.py ]; then
        printf '%s\n' 'This checkout lacks the public setup check. Use a fresh public clone and keep the old build intact.' >&2
        exit 1
    fi
    git ls-files --error-unmatch -- code/check_public_checkout.py > /dev/null
    python3 -B code/check_public_checkout.py
    if [ ! -x .venv/bin/python ]; then
        python3 -m venv .venv
    fi
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -m pip check
    .venv/bin/python code/check_setup.py
    .venv/bin/python -m ipykernel install --sys-prefix --name industrial-safety --display-name 'Industrial Safety (.venv)'
    .venv/bin/python -m notebook main.ipynb --ip=127.0.0.1
)
```

Select **Industrial Safety (.venv)** in the notebook and follow [step 3](#3-run-the-cells-and-try-an-incident). If you prefer the terminal walkthrough, replace the final notebook launch with `.venv/bin/python code/showcase.py`. If environment creation fails because `venv` is missing, install the venv support for your Python through your operating system's package manager, then rerun the block. Package or setup errors must be resolved before continuing.

## Prefer the terminal?

I want people to be able to see what this does without setting up a training machine. The walkthrough runs the actual backend with a smaller workload. It does not replay canned decisions.

It works through six different observations, shows what triggered each investigation, builds the queries, retrieves authorities, and returns a decision or sends the case to review. It also checks the citation guard, demonstrates the learning approval rules, and runs a 16-case retrieval benchmark across 16 hazard families.

You need Git and Python 3.11 or newer. No GPU, Ollama server, model download, or account is needed for the default run. On Windows, first choose a fresh or existing checkout in [step 2](#2-install-and-open-the-notebook), then run this CLI-only setup. Linux/macOS readers can use the [CPU quickstart](#linux-and-macos-cpu-quickstart) and its terminal option.

```powershell
& {
    $ErrorActionPreference = 'Stop'
    if (-not $SafetyProjectRoot -or (Get-Location).Path -ne $SafetyProjectRoot) { throw 'Select a checkout in step 2 first.' }
    python -B code/check_public_checkout.py
    if ($LASTEXITCODE -ne 0) { throw 'Public checkout validation failed. Stop before installing anything.' }
    if (-not (Test-Path -LiteralPath '.\.venv\Scripts\python.exe')) {
        python -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed.' }
    }
    .\.venv\Scripts\python.exe -m pip install -r requirements-showcase.txt
    if ($LASTEXITCODE -ne 0) { throw 'Package installation failed. Stop before running the walkthrough.' }
    .\.venv\Scripts\python.exe code/showcase.py
    if ($LASTEXITCODE -ne 0) { throw 'The walkthrough failed; inspect the first error.' }
}
```

There is no second clone step here.

The default run uses CPU-based lexical retrieval and the existing applicability and policy checks. Live results are labeled separately from the saved full-audit, hybrid-retrieval, incident-coverage, and QLoRA results. Those larger runs are not repeated by the walkthrough. The camera examples are structured observations, not live image recognition.

Try your own incident or keep the session open:

```powershell
.\.venv\Scripts\python.exe code/showcase.py --text "A wire-rope sling with broken outer wires remained in an active lift"
.\.venv\Scripts\python.exe code/showcase.py --interactive
```

For structured input, detailed evidence, or a larger sample:

```powershell
.\.venv\Scripts\python.exe code/showcase.py --input data/example_camera_observation.json --json
.\.venv\Scripts\python.exe code/showcase.py --benchmark-cases 64
.\.venv\Scripts\python.exe code/showcase.py --out benchmark_runs/showcase/my_first_run.json
```

The tour handles up to six observations and 64 benchmark cases per run. Use `--benchmark-cases 0` to skip the benchmark. It does not write learning memory, train models, or run anything in the background. Saving a report is optional; exports stay under the ignored showcase directory and cannot overwrite an existing file. To save another run, choose a new filename such as `my_second_run.json`. The interactive prompt is always offline and ends with `quit`.

If Ollama and a local model are already installed, you can allow one model request for a case the policy cannot resolve:

```powershell
.\.venv\Scripts\python.exe code/showcase.py --reasoner --model qwen3.5:9b --timeout 30
```

That request uses lexical retrieval, the existing citation guard, a limited context, and a 220-token generation limit. It does not build dense embeddings or download a model. The timeout is a network read timeout, not a guarantee of total runtime. A missing or unavailable model leaves the case in review. Smaller installed models can be selected with `--model`, but their output quality is not established by the saved QLoRA results.

This is a research system. A retrieved citation is not proof of a violation, and a clear result applies only to the condition checked. See the [advanced guide](docs/SETUP_AND_EXPERIMENTS.md) for the training and evaluation tools.

## Run the examples again

After setup, open a terminal in the public checkout. On Windows use the following commands. On Linux or macOS replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

```powershell
.\.venv\Scripts\python.exe -B code/showcase.py --text "A charger is hanging loose above a warehouse aisle." --benchmark-cases 0
.\.venv\Scripts\python.exe -B code/decision_replay.py --check
.\.venv\Scripts\python.exe -B code/camera_review_demo.py
```

The first command follows the report at the top of the page. The second checks the [decision table](docs/DECISION_REPLAY.md). The third follows one synthetic camera cue into review. None of these commands downloads weights or trains a model.

## From a camera cue to review

A report can start with a short description or a frame someone needs to check. In `camera_review_demo.py`, the third synthetic score triggers review. The investigator keeps the frame reference and brings back reading material. The description is supplied by the example. No image was analyzed and no violation was assigned.

The smaller `python -B code/vision_review_demo.py` example runs with Python 3.11 or newer and no extra packages. It also prints counts from an earlier smoke study. Of 47 marked frames, 27 reached review. The first proposed box matched the annotation in 9 of those 27. [How the scan and the saved study differ](docs/OFFLINE_VISION.md).

### [Can you follow two strands behind an obstruction?](docs/WIRE_TRACING.md)

The **experimental wire tracer** is an optional CPU module that follows light and dark lines in a still image. Try it with two synthetic strands nine pixels apart. The preview marks where each strand disappears and leaves the gap open. The agent keeps the frame in **REVIEW** even if it finds no line. No model weights are needed.

### [What Can Happen Between Eight Frames?](research/eight_frames/README.md)

If a box falls off a pallet in half a second, do I get a frame of it falling? I tried two ways of picking eight frames from an eight-second synthetic clip. Both missed the fall entirely for 62 of 226 possible starts. You can move the fall yourself in the offline example and check the counts with Python.

## How to read a decision

- **REVIEW** leaves the conclusion open. Read the follow-up questions and check the source text.
- **VIOLATION** flags the reported condition under the program's rules. A qualified reviewer still needs to check the facts and applicability.
- **CLEAR** applies only to the condition checked. **NO_ACTION** means nothing triggered an investigation.
- **UNPARSED** means the optional model reply failed the format checks. A missing excerpt or an unsupported citation also leaves the decision unresolved.

The [decision checks](docs/DECISION_SCORING.md) explain the scoring. The [charger example](docs/USEFUL_SAFETY_ASSESSMENT.md) and [wording comparison](docs/WORDING_RETRIEVAL.md) show how the search handles incomplete reports and different wording.

## Earlier experiments

In [Safety72 v2](research/safety72_v2/README.md) I asked how often I'd find the expected section if I stopped after four results. I found 72 distinct descriptions in 1,000 synthetic records. After separating the pilot, I had 28 descriptions with a section I could check. I compared three searches and two ways of combining their results. The original search found 16 of 28 in the first four, both combinations found 18 and searching whole sections found 21.

The [results report](docs/RESULTS.md) covers earlier audits, retrieval, fine-tuning and calibration. Their settings and denominators differ from the replay above. The [retrieval comparison](docs/RETRIEVAL_IMPROVEMENT.md) asks whether the search found the expected section. The replay asks which section the program actually returned when it flagged a report.

See the [Fresh QLoRA result](docs/SETUP_AND_EXPERIMENTS.md#fresh-qlora-result) for the saved 56-case comparison. The [setup and experiment guide](docs/SETUP_AND_EXPERIMENTS.md) also covers the scope of the legal sources, including 49 U.S.C. 21103, and the optional tools. Historical results stay separate from independent evaluation and model promotion.

With the full notebook dependencies installed, run `python -B code/validate_notebook.py` and `python -B code/public_results.py --check` using the project environment. See the [analytics workflow](docs/ANALYTICS_WORKFLOW.md) for the calculations and the [privacy checks](docs/PUBLICATION_PRIVACY.md) before sharing files.

This is a research walkthrough. A qualified safety professional should review real incidents.

## License

MIT. See [LICENSE](LICENSE).
