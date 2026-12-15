---
trigger: always_on
---

# Folders
- Source changes go into "Lib" or "Demos" only, unless the user says otherwise.
- Any test unit or test script must be placed into the "Demos" folder, never into "Lib".
- Never touch any files inside a "backup" folder.
- "output" is the sandbox for builds and test runs: executables, DCUs, datasets, caches and model artifacts live there.
  Everything in "output" is disposable except "output/datasets" and "output/config.json".

# Compiling
- Compiling from the CLI is allowed. Use the Win64 command-line compiler (dcc64.exe from RAD Studio 37.0)
  through "Demos/trainer/build_trainer.bat", which writes the exe to "output" and DCUs to "output/dcu".
- MrMath is expected at E:\DEVELOPER\LibDX\MrMath (override with the MRMATH_DIR environment variable).
  Its Matrix.pas carries the Dolphin patch (Demos/MRMATH_PATCH.md); the build script refuses an unpatched one.
- A build must compile with zero errors; report warnings/hints that are new to the change.

# Running
- Long training runs are started by the user unless they ask otherwise; short smoke runs in "output" are fine.
- Use the trainer's "-y" flag for unattended runs (no console prompts).
