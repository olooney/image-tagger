# Agent Notes

- Default CLI verbosity is `1`; preserve quiet/progress output behavior when adding workflow features.
- CLI handlers receive the final `args.verbose` integer after `-v`/`-q` deltas are resolved; pass it explicitly through long-running functions rather than reading CLI globals.
- For command-line display of filenames, use `quote_display_path()` so paths are quoted only when needed.
- For file operations, print the operation with ` ...` and no newline before running it, then print `success!` or `error!` after.
- Keep Python functions and methods annotated with terse necessary docstrings; annotate module globals when adding them.
- Prefer `typing.Literal` over `Enum` for constrained string fields.
- For multiline function signatures and long literals, use trailing commas and one item or argument per line.
- Add short one-line comments before non-obvious code blocks, not at the end of code lines.
- Do not move dev tools such as `pytest`, `pre-commit`, or `ty` out of runtime dependencies unless explicitly requested.
- Always use `uv` for Python dependency and environment operations so `uv.lock` stays in sync with `pyproject.toml`.
- NEVER touch or modify the user's `.stackmap` config file. You may modify `tests/.stackmap` when writing tests.
- `hidden` and `pinned` are independent explicit user decisions. Missing, blank, or false values default to visible and unpinned. A pin never overrides hiding.
- Dedupe chooses its survivor normally, regardless of either flag. After successful removal, set each flag on the survivor if either copy had it; add a metadata row if needed. Do not transfer flags on a dry run or failed removal.
- Preserve pins when shelving, thumbnailing visible images, or pruning duplicate metadata rows. The review card's one-click pin changes only its own control, not unsaved metadata edits.
- A capped wall fits visible pins first, then recent visible images, then random images. Count double-wide images as two cells, infer widths from all visible candidates before sampling, and order only the selected images. Error if visible pins alone exceed the cap.
