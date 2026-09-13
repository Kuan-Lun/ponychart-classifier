# AGENTS.md

This file provides guidance to Codex (Codex.ai/code) when working with code in
this repository.

## Project Overview

PonyChart Classifier is a multi-label image classifier for HentaiVerse PonyChart
characters (6 classes). It uses transfer learning with ImageNet-pretrained
backbones, trains in PyTorch, and exports to ONNX for CPU-only inference.

## Commands

```bash
# Install (runtime only)
uv pip install .

# Install for development (training + dev tools)
uv pip install -e ".[train,dev]"

# Label images (Tkinter GUI)
uv run python -m app.label_images

# Type checking
uv run mypy src/ app/

# Linting
uv run ruff check src/ app/

# Rebuild venv from scratch — use when the venv is corrupted, e.g. after a
# Python version upgrade and tools like black/mypy fail with
# `ModuleNotFoundError: No module named '..._mypyc'`. Destructive: wipes
# .venv, uv.lock, and all caches before recreating with [train,dev] extras.
./scripts/rebuild-env.sh

```

Quality is enforced via MyPy (strict mode), Ruff, and pytest.

```bash
# Run tests
uv run pytest tests/
```

## Project Structure

When you need to understand the directory layout, run `tree -I
'__pycache__|*.egg-info|.venv|rawimage|checkpoints' -L 3` instead of maintaining
a static listing here.

## Key Design Decisions

- `training/constants.py` is the **single source of truth** for all
  hyperparameters
- **Resume training** auto-detects checkpoint compatibility and triggers
  from-scratch retraining if new data ratio exceeds 5% or validation set size
  increases
- **Hash-based splitting** groups samples by timestamp so related crops stay
  together; assignment is deterministic regardless of dataset size
- **Threshold optimization** tunes per-class sigmoid thresholds on validation
  data for multi-label F1

## Design Principles

- 除使用者在目前任務明確指定限制外，設計時不以最小修改或向後相容
  作為限制；在已授權任務範圍內以程式碼品質優先，選擇架構、可讀性與
  可測試性最好的完整結果。
- 開始實作時須說明上述設計原則；完成時須如實說明是否遵守，以及具體
  的設計取捨。若實際受到最小修改或向後相容限制，須揭露限制來源及
  影響，不得宣稱未受限制。

- Follow SOLID principles: single responsibility, open/closed, Liskov
  substitution, interface segregation, dependency inversion

## Running Python

- Always use `uv run python` to run scripts, tests, or ad-hoc snippets (use `uv
  run --extra train python` when training dependencies are needed).

## Code Style

- **Sync obligation for tooling configuration:** the IDE save pipeline and the
  Stop hook pipeline are kept in lockstep across the locations below. Any change
  to one of them requires matching updates to the others in the same change.
  - Python formatting/lint/type-check:
    [.vscode/settings.json](.vscode/settings.json) (`[python]` block), the
    `[tool.ruff]` section of [pyproject.toml](pyproject.toml),
    [mypy.ini](mypy.ini), the shared implementation at
    [scripts/hooks/finalize-python.sh](scripts/hooks/finalize-python.sh), and
    the Codex wrapper at
    [.Codex/hooks/finalize-python.sh](.Codex/hooks/finalize-python.sh).
  - Markdown formatting: [.vscode/settings.json](.vscode/settings.json)
    (`[markdown]` block), the shared implementation at
    [scripts/hooks/finalize-markdown.sh](scripts/hooks/finalize-markdown.sh),
    and the Codex wrapper at
    [.Codex/hooks/finalize-markdown.sh](.Codex/hooks/finalize-markdown.sh).
  - Agent wiring: Claude's Stop hooks are configured in
    [.claude/settings.local.json](.claude/settings.local.json) and call the
    shared scripts directly. Codex keeps stable hook entrypoints under
    [.Codex/hooks](.Codex/hooks) that delegate to those same shared scripts.
  - Tool versions: the `dev` group of `[project.optional-dependencies]` in
    [pyproject.toml](pyproject.toml) pins `black`, `ruff`, `mypy`, and
    `pymarkdownlnt`. Both the IDE pipeline (when invoked via `uv run`) and the
    shared hook scripts resolve to these venv-installed versions, so bumping any
    of them must be done here — not via Homebrew or any other system-wide
    install.
- Python version range: refer to `requires-python` in
  [pyproject.toml](pyproject.toml)

## 完成回報

最終回覆必須包含：

- 明確說明本次是否在不考慮最小修改、也不以向後相容為限制的條件下，
  遵守程式碼品質優先要求，並提供具體依據。
- 明確判定本次是「不向後相容」或「品質優先後恰好向後相容」，說明受
  影響的介面、行為或資料格式及判定依據；不得只回覆「相容修正」或
  版本分類。若使用者明確要求保留相容，須如實說明此限制，不得稱為
  「恰好相容」。純文件或政策變更須說明沒有執行期介面或資料格式變更。
- 若不向後相容，進一步明確判定「可提供一次性相容性轉換工具」或
  「無法提供一次性相容性轉換工具」，並說明理由。尚未確認可行性時，
  須明示待確認事項，不得把未調查視為不可行。
- 轉換工具可行時，分開回報「可提供」與「已提供」；在已授權範圍內提供
  並驗證工具，附位置、使用方式、適用範圍及限制。尚未提供時須說明
  原因與待辦，不得宣稱相容性問題已解決。
- 無法提供轉換工具時，列出資料影響與確切的人工處理、刪除或重建範圍，
  並明示可保留的項目；不得只籠統要求「全部重建」。
