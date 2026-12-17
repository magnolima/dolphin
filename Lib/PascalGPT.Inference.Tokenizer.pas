unit PascalGPT.Inference.Tokenizer;

{ Shared byte BPE with separate Dolphin and Hugging Face text pipelines. }

interface

uses
  System.SysUtils, System.JSON, System.RegularExpressions, System.Generics.Collections;

type
  IInferenceTokenizer = interface
    function PrefixIDs: TArray<Integer>;
    function Encode(const Text: string): TArray<Integer>;
    function Decode(const IDs: array of Integer): string;
    function DecodeToken(ID: Integer): TBytes;
    function VocabSize: Integer;
  end;

  TByteBPETokenizer = class abstract(TInterfacedObject, IInferenceTokenizer)
  private type
    TMerge = record
      Rank, ID: Integer;
    end;
  private
    FBytes: TArray<TBytes>;
    FDecoder: TMBCSEncoding;
    FMerges: TDictionary<UInt64, TMerge>;
    FByteIDs: array[Byte] of Integer;
    procedure CheckID(ID: Integer);
  protected
    FSplit: TRegEx;
    FExternalAdded: Boolean; // Some HF vocabularies keep added tokens solely in added_tokens.
    FDropMissingBytes: Boolean;
    FPrefixIDs: TArray<Integer>;
    procedure LoadVocabulary(const FileName: string); virtual;
    procedure ReadVocabulary(Model, Root: TJSONObject);
    procedure EncodePiece(const Piece: string; Output: TList<Integer>);
    procedure ReadPipeline(Root: TJSONObject); virtual; abstract;
    procedure SplitText(const Text: string; Output: TList<Integer>);
    procedure EncodeText(const Text: string; Output: TList<Integer>); virtual; abstract;
  public
    constructor Create(const FileName: string);
    destructor Destroy; override;
    function PrefixIDs: TArray<Integer>;
    function Encode(const Text: string): TArray<Integer>;
    function Decode(const IDs: array of Integer): string;
    // Tokens can end partway through a UTF-8 character. Stream their bytes.
    function DecodeToken(ID: Integer): TBytes;
    function VocabSize: Integer;
  end;

  TDolphinTokenizer = class(TByteBPETokenizer)
  protected
    procedure ReadPipeline(Root: TJSONObject); override;
    procedure EncodeText(const Text: string; Output: TList<Integer>); override;
  end;

  TGPT2Tokenizer = class(TByteBPETokenizer)
  private
    FEndID: Integer;
  protected
    procedure ReadPipeline(Root: TJSONObject); override;
    procedure EncodeText(const Text: string; Output: TList<Integer>); override;
  end;

// Raw Encode never applies the single-sequence prompt template.
function EncodePrompt(const Tokenizer: IInferenceTokenizer; const Text: string): TArray<Integer>;

implementation

uses
  System.IOUtils;

const
  EndOfText = '<|endoftext|>';
  Specials: array[256..259] of string = ('<PAD>', '<UNK>', '<BOS>', '<EOS>');

function PairKey(Left, Right: Integer): UInt64; inline;
begin
  Result := (UInt64(Left) shl 32) or Cardinal(Right);
end;

procedure Require(Condition: Boolean; const Detail: string);
begin
  if not Condition then
    raise EConvertError.Create('Invalid or unsupported byte BPE tokenizer: ' + Detail);
end;

constructor TByteBPETokenizer.Create(const FileName: string);
begin
  inherited Create;
  FMerges := TDictionary<UInt64, TMerge>.Create;
  // Like HF byte-level decoding, replace invalid or incomplete UTF-8 with U+FFFD.
  FDecoder := TMBCSEncoding.Create(65001, 0, 0);
  LoadVocabulary(FileName);
  for var ID in FPrefixIDs do
    Require((ID >= 0) and (ID < VocabSize), 'template token ID');
end;

procedure TByteBPETokenizer.LoadVocabulary(const FileName: string);
begin
  var Root := TJSONObject.ParseJSONValue(TFile.ReadAllText(FileName, TEncoding.UTF8));
  try
    Require(Root is TJSONObject, 'expected JSON object');
    ReadPipeline(TJSONObject(Root));
    ReadVocabulary(Root.GetValue<TJSONObject>('model'), TJSONObject(Root));
  finally
    Root.Free;
  end;
end;

destructor TByteBPETokenizer.Destroy;
begin
  FDecoder.Free;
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

procedure TGPT2Tokenizer.ReadPipeline(Root: TJSONObject);
const
  // The Unicode White_Space property in the GPT-2 regular expression.
  WS = '\p{Z}\x09-\x0D\x{0085}';
  Pattern = '''s|''t|''re|''ve|''m|''ll|''d| ?\p{L}+| ?\p{N}+| ?[^' + WS +
    '\p{L}\p{N}]+|[' + WS + ']+(?![^' + WS + '])|[' + WS + ']+';
begin
  var Pre := Root.GetValue<TJSONObject>('pre_tokenizer');
  Require((Root.GetValue('normalizer') is TJSONNull) and (Pre.GetValue<string>('type') = 'ByteLevel')
    and not Pre.GetValue<Boolean>('add_prefix_space') and Pre.GetValue<Boolean>('use_regex', True)
    and (Root.GetValue<string>('decoder.type') = 'ByteLevel'), 'GPT-2 pipeline');
  var Added := Root.GetValue<TJSONArray>('added_tokens');
  Require((Added.Count = 1) and (Added.Items[0].GetValue<string>('content') = EndOfText)
    and Added.Items[0].GetValue<Boolean>('special'), 'GPT-2 special token');
  FEndID := Added.Items[0].GetValue<Integer>('id');
  FSplit := TRegEx.Create(Pattern, [roCompiled, roSingleLine]);
end;

procedure TByteBPETokenizer.ReadVocabulary(Model, Root: TJSONObject);
var
  Lookup: TDictionary<string, Integer>;
  Rule: TMerge;

  function TokenID(const Symbol: string): Integer;
  begin
    if not Lookup.TryGetValue(Symbol, Result) then
      raise EConvertError.Create('Unknown BPE symbol: ' + Symbol);
  end;

begin
  // The original GPT-2 JSON predates the explicit BPE type and flags.
  Require((Model.GetValue<string>('type', 'BPE') = 'BPE') and
    not Model.GetValue<Boolean>('ignore_merges', False) and
    not Model.GetValue<Boolean>('byte_fallback', False), 'BPE model');
  var Vocab := Model.GetValue<TJSONObject>('vocab');
  var Merges := Model.GetValue<TJSONArray>('merges');
  var Added := Root.GetValue<TJSONArray>('added_tokens');
  if FDropMissingBytes then
    Require((Model.GetValue('unk_token') = nil) or (Model.GetValue('unk_token') is TJSONNull),
      'missing byte with an unknown-token replacement');
  // Added tokens may already be in vocab. Bound the allocation by the number
  // of entries, never by a potentially corrupt ID.
  SetLength(FBytes, Vocab.Count + Added.Count);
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
      if (Self is TDolphinTokenizer) and (B = 32) and not Lookup.ContainsKey(Symbol) then
        Lookup.Add(Symbol, B);
      if FDropMissingBytes and not Lookup.ContainsKey(Symbol) then
      begin
        FByteIDs[B] := -1;
        Continue;
      end;
      var ID := TokenID(Symbol);
      Require((ID < Length(FBytes)) and (FBytes[ID] = nil) and (not (Self is TDolphinTokenizer) or (ID = B)),
        'byte ID ' + IntToStr(B));
      FByteIDs[B] := ID;
      FBytes[ID] := TBytes.Create(Byte(B));
    end;

    for var Rank := 0 to Merges.Count - 1 do
    begin
      var Entry := Merges.Items[Rank];
      var Parts: TArray<string>;
      if (Entry is TJSONArray) and (TJSONArray(Entry).Count = 2) then
        Parts := TArray<string>.Create(TJSONArray(Entry).Items[0].Value, TJSONArray(Entry).Items[1].Value)
      else
        Parts := Entry.Value.Split([' ']);
      Require(Length(Parts) = 2, 'merge at rank ' + IntToStr(Rank));
      var Left := TokenID(Parts[0]);
      var Right := TokenID(Parts[1]);
      Rule.ID := TokenID(Parts[0] + Parts[1]);
      Rule.Rank := Rank;
      Require((FBytes[Left] <> nil) and (FBytes[Right] <> nil) and
        (FBytes[Rule.ID] = nil), 'merge order at rank ' + IntToStr(Rank));
      FMerges.Add(PairKey(Left, Right), Rule);
      FBytes[Rule.ID] := FBytes[Left] + FBytes[Right];
    end;
    // Special IDs cannot participate in ordinary merges.
    for var Token in Added do
    begin
      var ID := Token.GetValue<Integer>('id');
      var Name := Token.GetValue<string>('content');
      if FExternalAdded and not Lookup.ContainsKey(Name) then
        Lookup.Add(Name, ID);
      Require((ID >= 0) and (ID < Length(FBytes)) and (FBytes[ID] = nil) and
        (TokenID(Name) = ID), 'special token ID');
      FBytes[ID] := TEncoding.UTF8.GetBytes(Name);
    end;
    // Each byte, merge and added token above must own a distinct, dense ID.
    Require(Lookup.Count <= Length(FBytes), 'vocabulary size');
    for var I := 0 to High(FBytes) do
      Require((FBytes[I] <> nil) = (I < Lookup.Count), 'non-contiguous vocabulary IDs');
    SetLength(FBytes, Lookup.Count);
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

procedure TByteBPETokenizer.EncodePiece(const Piece: string; Output: TList<Integer>);
var
  IDs: TArray<Integer>;
  Best, Candidate: TMerge;
  BestKey: UInt64;
begin
  var Bytes := TEncoding.UTF8.GetBytes(Piece);
  SetLength(IDs, Length(Bytes));
  var Count := 0;
  for var B in Bytes do
  begin
    var ID := FByteIDs[B];
    if ID < 0 then Continue; // SmolLM2 omits some bytes before BPE merges.
    IDs[Count] := ID;
    Inc(Count);
  end;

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

procedure TByteBPETokenizer.SplitText(const Text: string; Output: TList<Integer>);
begin
  var Offset := 1;
  for var Match in FSplit.Matches(Text) do
  begin
    Require((Match.Index = Offset) and (Match.Length > 0), 'incomplete pre-tokenizer split');
    EncodePiece(Match.Value, Output);
    Inc(Offset, Match.Length);
  end;
  Require(Offset = Length(Text) + 1, 'unmatched input after split');
end;

procedure TDolphinTokenizer.EncodeText(const Text: string; Output: TList<Integer>);
begin
  SplitText(Normalize(Text), Output);
end;

procedure TGPT2Tokenizer.EncodeText(const Text: string; Output: TList<Integer>);
begin
  var Start := 1;
  while Start <= Length(Text) do
  begin
    var Marker := Pos(EndOfText, Text, Start);
    if Marker = 0 then
    begin
      SplitText(Copy(Text, Start, MaxInt), Output);
      Break;
    end;
    SplitText(Copy(Text, Start, Marker - Start), Output);
    Output.Add(FEndID);
    Start := Marker + Length(EndOfText);
  end;
end;

function TByteBPETokenizer.PrefixIDs: TArray<Integer>;
begin
  Result := Copy(FPrefixIDs);
end;

function EncodePrompt(const Tokenizer: IInferenceTokenizer; const Text: string): TArray<Integer>;
begin
  Result := Tokenizer.PrefixIDs + Tokenizer.Encode(Text);
end;

function TByteBPETokenizer.Encode(const Text: string): TArray<Integer>;
begin
  var IDs := TList<Integer>.Create;
  try
    EncodeText(Text, IDs);
    Result := IDs.ToArray;
  finally
    IDs.Free;
  end;
end;

function TByteBPETokenizer.VocabSize: Integer;
begin
  Result := Length(FBytes);
end;

procedure TByteBPETokenizer.CheckID(ID: Integer);
begin
  if (ID < 0) or (ID >= Length(FBytes)) then
    raise EArgumentOutOfRangeException.CreateFmt('Invalid token ID %d', [ID]);
end;

function TByteBPETokenizer.DecodeToken(ID: Integer): TBytes;
begin
  CheckID(ID);
  Result := Copy(FBytes[ID]);
end;

function TByteBPETokenizer.Decode(const IDs: array of Integer): string;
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
  Result := FDecoder.GetString(Buffer);
end;

end.
