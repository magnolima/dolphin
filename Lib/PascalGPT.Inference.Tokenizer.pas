unit PascalGPT.Inference.Tokenizer;

{ Standalone inference tokenizer for Dolphin's ExportHFTokenizer format.
  Text goes through normalization and BPE. Only callers insert special IDs. }

interface

uses
  System.SysUtils, System.JSON, System.RegularExpressions, System.Generics.Collections;

type
  IInferenceTokenizer = interface
    function Encode(const Text: string): TArray<Integer>;
    function Decode(const IDs: array of Integer): string;
    function DecodeToken(ID: Integer): TBytes;
    function VocabSize: Integer;
  end;

  TDolphinTokenizer = class(TInterfacedObject, IInferenceTokenizer)
  private type
    TMerge = record
      Rank, ID: Integer;
    end;
  private
    FBytes: TArray<TBytes>;
    FMerges: TDictionary<UInt64, TMerge>;
    FSplit: TRegEx;
    procedure ReadPipeline(Root: TJSONObject);
    procedure ReadVocabulary(Model: TJSONObject);
    procedure EncodePiece(const Piece: string; Output: TList<Integer>);
    procedure CheckID(ID: Integer);
  public
    constructor Create(const FileName: string);
    destructor Destroy; override;
    function Encode(const Text: string): TArray<Integer>;
    function Decode(const IDs: array of Integer): string;
    // Tokens can end partway through a UTF-8 character. Stream their bytes.
    function DecodeToken(ID: Integer): TBytes;
    function VocabSize: Integer;
  end;

implementation

uses
  System.IOUtils;

const
  Specials: array[256..259] of string = ('<PAD>', '<UNK>', '<BOS>', '<EOS>');

function PairKey(Left, Right: Integer): UInt64; inline;
begin
  Result := (UInt64(Left) shl 32) or Cardinal(Right);
end;

procedure Require(Condition: Boolean; const Detail: string);
begin
  if not Condition then
    raise EConvertError.Create('Invalid or unsupported Dolphin tokenizer: ' + Detail);
end;

constructor TDolphinTokenizer.Create(const FileName: string);
begin
  inherited Create;
  FMerges := TDictionary<UInt64, TMerge>.Create;
  var Root := TJSONObject.ParseJSONValue(TFile.ReadAllText(FileName, TEncoding.UTF8));
  try
    Require(Root is TJSONObject, 'expected JSON object');
    ReadPipeline(TJSONObject(Root));
    ReadVocabulary(Root.GetValue<TJSONObject>('model'));
  finally
    Root.Free;
  end;
end;

destructor TDolphinTokenizer.Destroy;
begin
  FMerges.Free;
  inherited;
end;

procedure TDolphinTokenizer.ReadPipeline(Root: TJSONObject);
var
  Steps: TJSONArray;

  procedure CheckReplace(Index: Integer; const Kind, Pattern, Replacement: string);
  begin
    var Step := Steps.Items[Index];
    Require((Step.GetValue<string>('type') = 'Replace') and
      (Step.GetValue<string>('pattern.' + Kind) = Pattern) and
      (Step.GetValue<string>('content') = Replacement), 'normalizer step ' + IntToStr(Index));
  end;

begin
  // The fast single-pass normalizer below implements this exact sequence.
  Require(Root.GetValue<string>('normalizer.type') = 'Sequence', 'normalizer');
  Steps := Root.GetValue<TJSONArray>('normalizer.normalizers');
  Require(Steps.Count = 28, 'normalizer length');
  CheckReplace(0, 'Regex', '\A[\x00-\x20]+|[\x00-\x20]+\z', '');
  CheckReplace(1, 'Regex', '[ \t\r\n]+', ' ');
  for var I := 0 to 25 do
    CheckReplace(I + 2, 'String', Char(Ord('A') + I), Char(Ord('a') + I));

  Require(Root.GetValue<string>('pre_tokenizer.type') = 'Sequence', 'pre-tokenizer');
  Steps := Root.GetValue<TJSONArray>('pre_tokenizer.pretokenizers');
  Require(Steps.Count = 2, 'pre-tokenizer length');
  var Split := Steps.Items[0];
  var ByteLevel := Steps.Items[1];
  Require((Split.GetValue<string>('type') = 'Split') and
    (Split.GetValue<string>('behavior') = 'Isolated') and
    not Split.GetValue<Boolean>('invert'), 'split');
  Require((ByteLevel.GetValue<string>('type') = 'ByteLevel') and
    not ByteLevel.GetValue<Boolean>('add_prefix_space') and
    not ByteLevel.GetValue<Boolean>('use_regex') and
    (Root.GetValue<string>('decoder.type') = 'ByteLevel'), 'byte-level mapping');
  FSplit := TRegEx.Create(Split.GetValue<string>('pattern.Regex'), [roCompiled, roSingleLine]);

  var Added := Root.GetValue<TJSONArray>('added_tokens');
  Require(Added.Count = Length(Specials), 'special token count');
  var Seen: set of Byte;
  Seen := [];
  for var Item in Added do
  begin
    var ID := Item.GetValue<Integer>('id');
    Require((ID >= Low(Specials)) and (ID <= High(Specials)) and
      Item.GetValue<Boolean>('special') and (Item.GetValue<string>('content') = Specials[ID]),
      'special token');
    Require(not ((ID - Low(Specials)) in Seen), 'duplicate special token');
    Include(Seen, ID - Low(Specials));
  end;
end;

procedure TDolphinTokenizer.ReadVocabulary(Model: TJSONObject);
var
  Lookup: TDictionary<string, Integer>;
  Rule: TMerge;

  function TokenID(const Symbol: string): Integer;
  begin
    if not Lookup.TryGetValue(Symbol, Result) then
      raise EConvertError.Create('Unknown BPE symbol: ' + Symbol);
  end;

begin
  Require((Model.GetValue<string>('type') = 'BPE') and
    not Model.GetValue<Boolean>('ignore_merges') and
    not Model.GetValue<Boolean>('byte_fallback'), 'BPE model');
  var Vocab := Model.GetValue<TJSONObject>('vocab');
  var Merges := Model.GetValue<TJSONArray>('merges');
  SetLength(FBytes, 260 + Merges.Count);
  Lookup := TDictionary<string, Integer>.Create;
  try
    for var Pair in Vocab do
    begin
      var ID: Integer;
      Require((Pair.JsonValue is TJSONNumber) and TryStrToInt(Pair.JsonValue.Value, ID)
        and (ID >= 0) and (ID < Length(FBytes)), 'vocabulary ID');
      Lookup.Add(Pair.JsonString.Value, ID);
    end;

    // Base byte IDs are fixed by Dolphin. GPT-2 maps non-printing bytes
    // to consecutive code points starting at U+0100 in the JSON keys.
    var Extra := 256;
    for var B := 0 to 255 do
    begin
      var Symbol := Char(B);
      if not (B in [33..126, 161..172, 174..255]) then
      begin
        Symbol := Char(Extra);
        Inc(Extra);
      end;
      // Older pre-S20 exports could omit the standalone space (ID 32).
      if (B = 32) and not Lookup.ContainsKey(Symbol) then
        Lookup.Add(Symbol, B);
      Require(TokenID(Symbol) = B, 'byte ID ' + IntToStr(B));
      FBytes[B] := TBytes.Create(Byte(B));
    end;
    for var ID := Low(Specials) to High(Specials) do
    begin
      Require(TokenID(Specials[ID]) = ID, 'special token ID');
      FBytes[ID] := TEncoding.UTF8.GetBytes(Specials[ID]);
    end;
    Require(Lookup.Count = Length(FBytes), 'vocabulary size');

    for var Rank := 0 to Merges.Count - 1 do
    begin
      var Parts := Merges.Items[Rank].Value.Split([' ']);
      Require(Length(Parts) = 2, 'merge at rank ' + IntToStr(Rank));
      var Left := TokenID(Parts[0]);
      var Right := TokenID(Parts[1]);
      Rule.ID := TokenID(Parts[0] + Parts[1]);
      Rule.Rank := Rank;
      Require(((Left < 256) or (Left > 259)) and ((Right < 256) or (Right > 259)) and
        (FBytes[Left] <> nil) and (FBytes[Right] <> nil) and
        (FBytes[Rule.ID] = nil), 'merge order at rank ' + IntToStr(Rank));
      FMerges.Add(PairKey(Left, Right), Rule);
      FBytes[Rule.ID] := FBytes[Left] + FBytes[Right];
    end;
  finally
    Lookup.Free;
  end;
end;

function Normalize(const Text: string): string;
var
  N: Integer;
begin
  Result := Text.Trim;
  N := 0;
  for var I := 1 to Length(Result) do
  begin
    var C := Result[I];
    if CharInSet(C, [' ', #9, #10, #13]) then
    begin
      if (N > 0) and (Result[N] = ' ') then Continue;
      C := ' ';
    end
    else if CharInSet(C, ['A'..'Z']) then
      C := Char(Ord(C) + 32);
    Inc(N);
    Result[N] := C;
  end;
  SetLength(Result, N);
end;

procedure TDolphinTokenizer.EncodePiece(const Piece: string; Output: TList<Integer>);
var
  IDs: TArray<Integer>;
  Best, Candidate: TMerge;
  BestKey: UInt64;
begin
  var Bytes := TEncoding.UTF8.GetBytes(Piece);
  var Count := Length(Bytes);
  SetLength(IDs, Count);
  for var I := 0 to Count - 1 do
    IDs[I] := Bytes[I];

  // Match trainer BPE: merge all non-overlapping occurrences of the
  // lowest-ranked pair, left to right, then search the new sequence.
  while Count > 1 do
  begin
    BestKey := 0;
    Best.Rank := MaxInt;
    for var I := 0 to Count - 2 do
    begin
      var Key := PairKey(IDs[I], IDs[I + 1]);
      if FMerges.TryGetValue(Key, Candidate) and (Candidate.Rank < Best.Rank) then
      begin
        Best := Candidate;
        BestKey := Key;
      end;
    end;
    if Best.Rank = MaxInt then Break;
    var ReadAt := 0;
    var WriteAt := 0;
    while ReadAt < Count do
    begin
      if (ReadAt + 1 < Count) and (PairKey(IDs[ReadAt], IDs[ReadAt + 1]) = BestKey) then
      begin
        IDs[WriteAt] := Best.ID;
        Inc(ReadAt, 2);
      end
      else
      begin
        IDs[WriteAt] := IDs[ReadAt];
        Inc(ReadAt);
      end;
      Inc(WriteAt);
    end;
    Count := WriteAt;
  end;
  for var I := 0 to Count - 1 do
    Output.Add(IDs[I]);
end;

function TDolphinTokenizer.Encode(const Text: string): TArray<Integer>;
begin
  var IDs := TList<Integer>.Create;
  try
    var Normalized := Normalize(Text);
    var Offset := 1;
    for var Match in FSplit.Matches(Normalized) do
    begin
      Require((Match.Index = Offset) and (Match.Length > 0), 'incomplete pre-tokenizer split');
      EncodePiece(Match.Value, IDs);
      Inc(Offset, Match.Length);
    end;
    Require(Offset = Length(Normalized) + 1, 'unmatched input after split');
    Result := IDs.ToArray;
  finally
    IDs.Free;
  end;
end;

function TDolphinTokenizer.VocabSize: Integer;
begin
  Result := Length(FBytes);
end;

procedure TDolphinTokenizer.CheckID(ID: Integer);
begin
  if (ID < 0) or (ID >= Length(FBytes)) then
    raise EArgumentOutOfRangeException.CreateFmt('Invalid token ID %d', [ID]);
end;

function TDolphinTokenizer.DecodeToken(ID: Integer): TBytes;
begin
  CheckID(ID);
  Result := Copy(FBytes[ID]);
end;

function TDolphinTokenizer.Decode(const IDs: array of Integer): string;
var
  Buffer: TBytes;
  Size: NativeInt;
begin
  Size := 0;
  for var ID in IDs do
  begin
    CheckID(ID);
    Inc(Size, Length(FBytes[ID]));
  end;
  SetLength(Buffer, Size);
  var Offset: NativeInt := 0;
  for var ID in IDs do
  begin
    var Count := Length(FBytes[ID]);
    Move(FBytes[ID][0], Buffer[Offset], Count);
    Inc(Offset, Count);
  end;
  Result := TEncoding.UTF8.GetString(Buffer);
end;

end.
