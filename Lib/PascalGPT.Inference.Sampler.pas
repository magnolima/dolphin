unit PascalGPT.Inference.Sampler;

{ Adapted from VectaLM.Sampler. Each completion owns its random state.
  The caller supplies a fresh logits row and the history for this prompt. }

interface

type
  TSamplingParams = record
    Temperature, TopP, RepeatPenalty: Double;
    TopK, RepeatLastN: Integer;
    Seed: Cardinal;
    class function Defaults: TSamplingParams; static;
    procedure Validate;
  end;

  TSampler = record
  private
    FParams: TSamplingParams;
    FState: UInt64;
    function Uniform: Double;
    procedure Penalize(var Logits: TArray<Single>; const History: TArray<Integer>; Used: Integer);
  public
    class function Create(const Params: TSamplingParams): TSampler; static;
    function Sample(var Logits: TArray<Single>; const History: TArray<Integer>; Used: Integer): Integer;
  end;

implementation

uses
  System.SysUtils, System.Math, System.Generics.Collections, System.Generics.Defaults;

class function TSamplingParams.Defaults: TSamplingParams;
begin
  Result.Temperature := 0.8;
  Result.TopK := 50;
  Result.TopP := 0.9;
  Result.RepeatPenalty := 1;
  Result.RepeatLastN := 64;
  Result.Seed := 0;
end;

procedure TSamplingParams.Validate;
begin
  if IsNan(Temperature) or IsInfinite(Temperature) or (Temperature < 0) then
    raise EArgumentException.Create('Temperature must be finite and >= 0');
  if (TopK < 0) or IsNan(TopP) or (TopP <= 0) or (TopP > 1) then
    raise EArgumentException.Create('Expected top-k >= 0 and 0 < top-p <= 1');
  if IsNan(RepeatPenalty) or IsInfinite(RepeatPenalty) or (RepeatPenalty < 1) or
    (RepeatPenalty > MaxSingle) or (RepeatLastN < 0) then
    raise EArgumentException.Create('Expected repeat-penalty >= 1 and repeat-last-n >= 0');
end;

class function TSampler.Create(const Params: TSamplingParams): TSampler;
begin
  Params.Validate;
  Result.FParams := Params;
  Result.FState := UInt64(Params.Seed) + 1; // xorshift has an absorbing zero state.
end;

{$IFOPT Q+}
  {$DEFINE RESTORE_OVERFLOW}
  {$Q-}
{$ENDIF}
function TSampler.Uniform: Double;
begin
  // xorshift64* multiplies modulo 2^64.
  FState := FState xor (FState shr 12);
  FState := FState xor (FState shl 25);
  FState := FState xor (FState shr 27);
  Result := ((FState * UInt64(2685821657736338717)) shr 40) / 16777216.0;
end;
{$IFDEF RESTORE_OVERFLOW}
  {$Q+}
  {$UNDEF RESTORE_OVERFLOW}
{$ENDIF}

procedure TSampler.Penalize(var Logits: TArray<Single>; const History: TArray<Integer>; Used: Integer);
begin
  if (FParams.RepeatPenalty = 1) or (FParams.RepeatLastN = 0) then Exit;
  if (Used < 0) or (Used > Length(History)) then
    raise EArgumentException.Create('Invalid token history length');
  var Seen: TArray<Boolean>;
  SetLength(Seen, Length(Logits));
  for var I := Max(0, Used - FParams.RepeatLastN) to Used - 1 do
  begin
    var ID := History[I];
    if (ID < 0) or (ID >= Length(Logits)) then
      raise EArgumentException.Create('History token outside vocabulary');
    if Seen[ID] then Continue;
    Seen[ID] := True;
    if Logits[ID] > 0 then
      Logits[ID] := Logits[ID] / FParams.RepeatPenalty
    else
      Logits[ID] := Logits[ID] * FParams.RepeatPenalty;
  end;
end;

function TopCandidates(const Scores: TArray<Single>; K: Integer): TArray<Integer>;
var
  Candidates: TArray<Integer>;

  function Better(A, B: Integer): Boolean;
  begin
    Result := (Scores[A] > Scores[B]) or ((Scores[A] = Scores[B]) and (A < B));
  end;

  // The weakest of the K retained tokens sits at the root.
  procedure SiftDown(Index: Integer);
  begin
    var ID := Candidates[Index];
    while Index < K div 2 do
    begin
      var Child := 2 * Index + 1;
      if (Child + 1 < K) and Better(Candidates[Child], Candidates[Child + 1]) then
        Inc(Child);
      if not Better(ID, Candidates[Child]) then Break;
      Candidates[Index] := Candidates[Child];
      Index := Child;
    end;
    Candidates[Index] := ID;
  end;

begin
  if (K = 0) or (K > Length(Scores)) then K := Length(Scores);
  SetLength(Candidates, K);
  for var I := 0 to K - 1 do
    Candidates[I] := I;
  for var I := K div 2 - 1 downto 0 do
    SiftDown(I);
  for var I := K to High(Scores) do
    if Better(I, Candidates[0]) then
    begin
      Candidates[0] := I;
      SiftDown(0);
    end;
  TArray.Sort<Integer>(Candidates, TComparer<Integer>.Construct(
    function(const A, B: Integer): Integer
    begin
      if Scores[A] > Scores[B] then Exit(-1);
      if Scores[A] < Scores[B] then Exit(1);
      Result := A - B;
    end));
  Result := Candidates;
end;

function TSampler.Sample(var Logits: TArray<Single>; const History: TArray<Integer>; Used: Integer): Integer;
var
  Cumulative: TArray<Double>;
  Mass: Double;
begin
  if Length(Logits) = 0 then
    raise EArgumentException.Create('Missing logits');
  Penalize(Logits, History, Used);
  Result := 0;
  for var I := 0 to High(Logits) do
  begin
    if IsNan(Logits[I]) or IsInfinite(Logits[I]) then
      raise EInvalidOp.Create('Non-finite model logit');
    if Logits[I] > Logits[Result] then Result := I;
  end;
  if (FParams.Temperature = 0) or (FParams.TopK = 1) then Exit;

  var Candidates := TopCandidates(Logits, FParams.TopK);
  SetLength(Cumulative, Length(Candidates));
  Mass := 0;
  for var I := 0 to High(Candidates) do
  begin
    var Delta := Double(Logits[Candidates[I]]) - Logits[Result];
    if Delta >= -700.0 * FParams.Temperature then
      Mass := Mass + Exp(Delta / FParams.Temperature);
    Cumulative[I] := Mass;
  end;
  var Last := 0;
  while (Last < High(Cumulative)) and (Cumulative[Last] < FParams.TopP * Mass) do
    Inc(Last);
  var Pick := Uniform * Cumulative[Last];
  for var I := 0 to Last do
    if Pick < Cumulative[I] then Exit(Candidates[I]);
  Result := Candidates[Last];
end;

end.
