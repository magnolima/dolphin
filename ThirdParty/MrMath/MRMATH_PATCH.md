# MrMath changes needed by Dolphin

This folder is a copy of the classic MrMath sources (Apache License 2.0, see `LICENSE.txt`) with the
Dolphin changes below. It is included because Dolphin needs this patched, pinned version: current
upstream MrMath has a different API and does not work with Dolphin. Only the `.pas`/`.inc` sources,
the licence and the readme were copied; examples, tests and packages were left out.

Dolphin depends on [MrMath](https://github.com/mikerabat/mrmath) and needs one small addition to it:
three `TDoubleMatrix` multiply overloads that write into a **preallocated** result matrix instead of
allocating a new one. `PascalGPT.CUDA.Math.pas` (`TCUDAMath.MatMulCPUInto`) calls them.

When the patch is reapplied, wrap each block in `// DOLPHIN PATCH ... // END DOLPHIN PATCH` comments
as shown below, so the next MrMath update can be searched for and re-patched.

## The patch

Interface, next to the existing `Mult`/`MultT1`/`MultT2` declarations of `TDoubleMatrix`:

```pascal
    // DOLPHIN PATCH (see ThirdParty/MrMath/MRMATH_PATCH.md): multiply into a preallocated Result
    procedure Mult(Value : TDoubleMatrix; Result : TDoubleMatrix); overload; virtual;
    procedure MultT1(Value : TDoubleMatrix; Result : TDoubleMatrix); overload; virtual;
    procedure MultT2(Value : TDoubleMatrix; Result : TDoubleMatrix); overload; virtual;
    // END DOLPHIN PATCH
```

Implementation (anywhere in the implementation section of the same unit):

```pascal
// DOLPHIN PATCH (see ThirdParty/MrMath/MRMATH_PATCH.md): multiply into a preallocated Result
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
| Classic MrMath (`TDoubleMatrix` in `Matrix.pas`) | `ThirdParty/MrMath/Matrix.pas` in this repository | **In use**. `build_trainer.bat` and `build_gradcheck.bat` compile against it (override with `MRMATH_DIR`) and stop if the patch is missing. |
| New MrMath (upstream master, `TDoubleMatrix` moved to `src\DblMatrix.pas`) | none | Not used, and no migration planned (see below). |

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

(with `var ElemCount: Int64;` added to the function). Both changes are wrapped in `DOLPHIN PATCH` markers in
`Matrix.pas`, and its header notes that the file was modified.

## New upstream MrMath: not planned

Decision (2026-12-16): Dolphin stays on the patched classic MrMath above. There is no migration to the new
upstream MrMath (where `TDoubleMatrix` moved to `src\DblMatrix.pas` and the API changed: `Sum` → `SumAll`,
`SubRowMtx`/`SubColMtx` with index arrays renamed, no scalar `Add`, helpers can no longer reach
`fSubWidth`/`fSubHeight`). Any further change Dolphin needs is made in the patched copy
(`ThirdParty/MrMath/Matrix.pas`), wrapped in `// DOLPHIN PATCH ... // END DOLPHIN PATCH`, and
added to this file.
