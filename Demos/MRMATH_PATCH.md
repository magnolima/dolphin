# MrMath changes needed by Dolphin

Dolphin depends on [MrMath](https://github.com/mikerabat/mrmath) and needs one small addition to it:
three `TDoubleMatrix` multiply overloads that write into a **preallocated** result matrix instead of
allocating a new one. `PascalGPT.CUDA.Math.pas` (`TCUDAMath.MatMulCPUInto`) calls them.

When the patch is reapplied, wrap each block in `// DOLPHIN PATCH ... // END DOLPHIN PATCH` comments
as shown below, so the next MrMath update can be searched for and re-patched.

## The patch

Interface, next to the existing `Mult`/`MultT1`/`MultT2` declarations of `TDoubleMatrix`:

```pascal
    // DOLPHIN PATCH (see Dolphin Demos/MRMATH_PATCH.md): multiply into a preallocated Result
    procedure Mult(Value : TDoubleMatrix; Result : TDoubleMatrix); overload; virtual;
    procedure MultT1(Value : TDoubleMatrix; Result : TDoubleMatrix); overload; virtual;
    procedure MultT2(Value : TDoubleMatrix; Result : TDoubleMatrix); overload; virtual;
    // END DOLPHIN PATCH
```

Implementation (anywhere in the implementation section of the same unit):

```pascal
// DOLPHIN PATCH (see Dolphin Demos/MRMATH_PATCH.md): multiply into a preallocated Result
procedure TDoubleMatrix.Mult(Value: TDoubleMatrix; Result: TDoubleMatrix);
begin
     CheckAndRaiseError((Width > 0) and (Height > 0), 'No data assigned');
     CheckAndRaiseError((Result.Width = Value.fSubWidth) and (Result.Height = fSubHeight), 'Result dimension error');

     MatrixMult(Result.StartElement, Result.LineWidth, StartElement, Value.StartElement, fSubWidth, fSubHeight,
                Value.fSubWidth, Value.fSubHeight, LineWidth, Value.LineWidth);
end;

procedure TDoubleMatrix.MultT1(Value: TDoubleMatrix; Result: TDoubleMatrix);
begin
     CheckAndRaiseError((Width > 0) and (Height > 0), 'No data assigned');
     CheckAndRaiseError((Result.Width = Value.fSubWidth) and (Result.Height = fSubWidth), 'Result dimension error');

     MatrixMultT1Ex(Result.StartElement, Result.LineWidth, StartElement, Value.StartElement, fSubWidth, fSubHeight,
                Value.fSubWidth, Value.fSubHeight, LineWidth, Value.LineWidth, BlockMatrixCacheSize, doNone, nil);
end;

procedure TDoubleMatrix.MultT2(Value: TDoubleMatrix; Result: TDoubleMatrix);
begin
     CheckAndRaiseError((Width > 0) and (Height > 0), 'No data assigned');
     CheckAndRaiseError((Result.Width = Value.fSubHeight) and (Result.Height = fSubHeight), 'Result dimension error');

     MatrixMultT2Ex(Result.StartElement, Result.LineWidth, StartElement, Value.StartElement, fSubWidth, fSubHeight,
                Value.fSubWidth, Value.fSubHeight, LineWidth, Value.LineWidth, BlockMatrixCacheSize, doNone, nil);
end;
// END DOLPHIN PATCH
```

The bodies are the existing `function Mult/MultT1/MultT2(Value): TDoubleMatrix` with the
`ResultClass.Create(...)` line replaced by a dimension check on `Result`.

## Where it is applied

| MrMath version | File patched | Status |
|---|---|---|
| Classic MrMath (`TDoubleMatrix` in `Matrix.pas`), as used today | `E:\DEVELOPER\LibDX\MrMath\Matrix.pas` (same file as `E:\DEVELOPER\FONTES\PascalGPT\lib\Matrix.pas`, 2026-12-14) | **In use**. `Demos/trainer/build_trainer.bat` compiles against it and stops if the patch is missing. |
| New MrMath (upstream master, `TDoubleMatrix` moved to `src\DblMatrix.pas`) | none | Not used; the downloaded copy was removed. Dolphin needs the migration below first. |

The patched classic `Matrix.pas` also has one more Dolphin change, in `TDoubleMatrix.SubMatrix`
(the function that copies the sub-matrix into a `TDoubleDynArray`): the element count is computed in
`Int64`, empty matrices exit early, and a matrix with more than `High(Integer)` elements raises
`ERangeError` instead of overflowing. Stock 2025-11 code:

```pascal
     if fSubWidth*fSubHeight = 0 then
        exit;
     SetLength(Result, fSubWidth*fSubHeight);
```

Patched code:

```pascal
     if (fSubWidth <= 0) or (fSubHeight <= 0) then
        exit;
     ElemCount := Int64(fSubWidth) * Int64(fSubHeight);
     if ElemCount <= 0 then
        Exit;
     if ElemCount > High(Integer) then
        raise ERangeError.CreateFmt('SubMatrix too large: %dx%d (elements=%d)', [fSubWidth, fSubHeight, ElemCount]);
     SetLength(Result, Integer(ElemCount));
```

(with `var ElemCount: Int64;` added to the function). Neither change carries `DOLPHIN PATCH` markers
in the file yet; search for the `Result : TDoubleMatrix); overload; virtual;` declarations and `ElemCount`.

## Migrating Dolphin to the new MrMath (pending, Phase 4)

A trial compile against the new MrMath's `src` folder (patched as above) showed that the new MrMath is an API change,
not just a patch target:

- `TDoubleMatrix` lives in unit `DblMatrix`: about 30 Dolphin units need `DblMatrix` next to `Matrix` in `uses`.
- `M.Sum` (whole-matrix sum) is now `M.SumAll` (6 call sites).
- `SubRowMtx(idx)` / `SubColMtx(idx)` with an index array are now `SubRowMtxIdx` / `SubColMtxIdx` (4 sites).
- `Add(const Value: double)` (scalar) no longer exists (1 site, `PascalGPT.Helpers.pas`).
- The `TParallel.For` loops in `PascalGPT.Helpers.pas` helpers no longer compile (3 sites; most likely
  they use `fSubWidth/fSubHeight`, which the new class no longer exposes to helpers).
- The compiler stops at the first failing unit, so more differences may show up further down.

Plan: do it after Phase 1, behind the parity check. Either fix the call sites, or add the old
names to Dolphin's existing `TDoubleMatrixHelper` (Delphi allows only one active class helper per
type), then confirm the parity check and a training run give the same numbers as before.
