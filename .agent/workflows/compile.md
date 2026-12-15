---
description: Compile the Dolphin trainer demo with the command-line compiler
---

Builds `Demos/trainer/pascalgpt.trainer.dpr` for Win64 with dcc64 (RAD Studio 37.0).
The exe goes to `output\pascalgpt.trainer.exe`, DCUs to `output\dcu`.

1. Build (from the repository root)
   ```powershell
   cmd /c "Demos\trainer\build_trainer.bat"
   ```
   Optional: `cmd /c "Demos\trainer\build_trainer.bat debug"` adds the DEBUG define (memory-leak report on exit).

2. Run in the sandbox
   ```powershell
   cd output
   .\pascalgpt.trainer.exe -y -c config.json datasets\reddit-posts.txt
   ```
