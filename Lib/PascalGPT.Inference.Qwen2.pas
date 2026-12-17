unit PascalGPT.Inference.Qwen2;

{ Qwen2 and Llama decoders from Hugging Face SafeTensors (F32, F16 or BF16;
  computed in F32): RMSNorm, NeoX-style RoPE, grouped-query attention and a
  SwiGLU feed-forward. Qwen2 has Q/K/V biases; Llama's are optional
  (attention_bias for Q/K/V/O, mlp_bias for the feed-forward). Kernels live in
  Lib/Cuda/PascalGPT_Qwen2.cuh.
  The tokenizers read the matching tokenizer.json: added tokens are matched in
  the raw text and the remaining spans go through the model's pre-tokenizer
  and byte-level BPE. Qwen2: NFC, then Qwen's regex. Llama (SmolLM2 form): each
  digit alone, then the GPT-2 regex on the text between digits. }

interface

uses
  System.SysUtils, System.Classes, System.JSON, System.RegularExpressions, System.Generics.Collections,
  PascalGPT.Inference.CUDA, PascalGPT.Inference.Tokenizer, PascalGPT.Inference.Model;

type
  // Hugging Face added-vocabulary matching shared by the Qwen2 and Llama tokenizers.
  TAddedTokenizer = class abstract(TByteBPETokenizer)
  private
    FAddedNames: TArray<string>;
    FAddedIDs: TArray<Integer>;
    function MatchAdded(const Text: string; Index: Integer): Integer;
  protected
    procedure ReadAddedTokens(Root: TJSONObject);
    procedure ReadPostProcessor(Root: TJSONObject);
    procedure EncodeSpan(const Text: string; Output: TList<Integer>); virtual; abstract;
    procedure EncodeText(const Text: string; Output: TList<Integer>); override;
  end;

  TQwen2Tokenizer = class(TAddedTokenizer)
  private
    FNFC: Boolean;
  protected
    procedure LoadVocabulary(const FileName: string); override;
    procedure ReadPipeline(Root: TJSONObject); override;
    procedure EncodeSpan(const Text: string; Output: TList<Integer>); override;
  end;

  TLlamaTokenizer = class(TAddedTokenizer)
  private
    FDigits: TRegEx;
  protected
    procedure ReadPipeline(Root: TJSONObject); override;
    procedure EncodeSpan(const Text: string; Output: TList<Integer>); override;
  end;

  TQwen2Model = class(TInferenceModel)
  private type
    TLayer = record
      InputNorm, PostNorm, OBias, DownBias: TDevicePtr;
      QKV, GateUp: TProjectionGroup;
      O, Down: TDeviceMatrix;
      Keys, Values: TDevicePtr;
    end;
  private
    FWidth, FInner, FHeads, FKVHeads, FHeadDim, FQWidth, FKVWidth, FLayerCount: Integer;
    FEpsilon, FTheta: Single;
    FTied: Boolean;
    FEmbedding, FHead: TDeviceMatrix;
    FFinalNorm: TDevicePtr;
    FLayers: TArray<TLayer>;
    FEmbedKernel, FNormKernel, FLinearKernel, FRopeKernel, FAttentionKernel, FMultiplyKernel: Pointer;
    FScratch, FIds, FX, FNorm, FQuery, FAttention, FGate, FUp, FLogits: TDevicePtr;
    FFusedKernel, FPrefillKernel: Pointer;
    FCapacityBytes: UInt64;
    procedure Reserve(Rows, LogitRows: Integer);
    procedure Normalize(Gain, Source, Dest: TDevicePtr; Rows: Integer);
    procedure Project(const Weight: TDeviceMatrix; Bias, Source, Dest: TDevicePtr; Rows, Inputs, Outputs: Integer;
      Activation: TActivation = daNone; Residual: Boolean = False);
    procedure ProjectGroup(const Group: TProjectionGroup; A, B, C: TDevicePtr;
      Rows, FirstWidth, OtherWidth: Integer; Activation: TActivation);
    procedure Block(const Layer: TLayer; Rows: Integer);
    function Optional(Present: Boolean; const Name: string; Rows: Integer): TDevicePtr;
  protected
    FQKVBias, FOutputBias, FMlpBias: Boolean;
    class function ModelType: string; virtual;
    procedure ReadBiases(Config: TJSONObject); virtual;
    procedure ReadConfig(const FileName: string); override;
    procedure CheckVocabulary(TokenizerSize: Integer); override;
    procedure Bind; override;
  public
    LayerTrace: TStream; // Optional borrowed diagnostics stream for the parity probe.
    class function Tokenizer(const FileName: string): IInferenceTokenizer; override;
    function Forward(const Tokens: array of Integer; LastOnly: Boolean = False): TArray<Single>; override;
  end;

  TLlamaModel = class(TQwen2Model)
  protected
    class function ModelType: string; override;
    procedure ReadBiases(Config: TJSONObject); override;
  public
    class function Tokenizer(const FileName: string): IInferenceTokenizer; override;
  end;

implementation

uses
  Winapi.Windows, System.IOUtils, System.Math, PascalGPT.Inference.Weights, PascalGPT.Inference.GGUF;

const
  // Oniguruma's \s is Unicode White_Space; PCRE's is ASCII only. Same
  // expansion as TGPT2Tokenizer: \p{Z} plus TAB..CR and NEL.
  WS = '\p{Z}\x09-\x0D\x{0085}';
  // Qwen2's split pattern as stored in tokenizer.json (Oniguruma syntax).
  QwenPattern = '(?i:''s|''t|''re|''ve|''m|''ll|''d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}' +
    '| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+';
  QwenPCRE = '(?i:''s|''t|''re|''ve|''m|''ll|''d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}' +
    '| ?[^' + WS + '\p{L}\p{N}]+[\r\n]*|[' + WS + ']*[\r\n]+|[' + WS + ']+(?![^' + WS + '])|[' + WS + ']+';
  // ByteLevel(use_regex=true): the GPT-2 pattern.
  GPT2PCRE = '''s|''t|''re|''ve|''m|''ll|''d| ?\p{L}+| ?\p{N}+| ?[^' + WS +
    '\p{L}\p{N}]+|[' + WS + ']+(?![^' + WS + '])|[' + WS + ']+';

procedure Require(Condition: Boolean; const Detail: string);
begin
  if not Condition then
    raise EConvertError.Create('Invalid or unsupported Hugging Face tokenizer: ' + Detail);
end;

function IsNull(Value: TJSONValue): Boolean;
begin
  Result := (Value = nil) or (Value is TJSONNull);
end;

{ TAddedTokenizer }

procedure TAddedTokenizer.ReadAddedTokens(Root: TJSONObject);
begin
  // Qwen keeps <|endoftext|>, <|im_start|>, ... only in added_tokens. HF
  // matches every added token in the raw text, special or not.
  var Added := Root.GetValue<TJSONArray>('added_tokens');
  SetLength(FAddedNames, Added.Count);
  SetLength(FAddedIDs, Added.Count);
  for var I := 0 to Added.Count - 1 do
  begin
    var Item := Added.Items[I];
    Require(not Item.GetValue<Boolean>('lstrip', False) and not Item.GetValue<Boolean>('rstrip', False)
      and not Item.GetValue<Boolean>('single_word', False)
      and not Item.GetValue<Boolean>('normalized', False), 'added token flags');
    FAddedNames[I] := Item.GetValue<string>('content');
    FAddedIDs[I] := Item.GetValue<Integer>('id');
    Require(FAddedNames[I] <> '', 'empty added token');
  end;
  FExternalAdded := True;
end;

procedure TAddedTokenizer.ReadPostProcessor(Root: TJSONObject);

  procedure ReadTemplate(Processor: TJSONValue);
  begin
    // Prefix-only single template: [SpecialToken..., Sequence A]. A suffix
    // or a second sequence would need more than a prompt prefix.
    Require(Length(FPrefixIDs) = 0, 'more than one template');
    var Single := Processor.GetValue<TJSONArray>('single');
    var Specials := Processor.GetValue<TJSONObject>('special_tokens');
    Require((Single <> nil) and (Single.Count >= 1), 'template');
    for var I := 0 to Single.Count - 1 do
    begin
      var Piece := Single.Items[I];
      if I = Single.Count - 1 then
      begin
        Require(Piece.GetValue<string>('Sequence.id', '') = 'A', 'template must end with sequence A');
        Break;
      end;
      var Name := Piece.GetValue<string>('SpecialToken.id', '');
      Require(Name <> '', 'template piece before sequence A');
      var Entry := Specials.GetValue<TJSONObject>(Name);
      Require(Entry <> nil, 'template special token ' + Name);
      var IDs := Entry.GetValue<TJSONArray>('ids');
      Require(IDs.Count > 0, 'template special token ' + Name);
      for var ID in IDs do
        FPrefixIDs := FPrefixIDs + [ID.GetValue<Integer>];
    end;
  end;

  procedure ReadProcessor(Processor: TJSONValue);
  begin
    var Kind := Processor.GetValue<string>('type', '');
    if Kind = 'ByteLevel' then
      Exit; // Changes offsets only; the IDs are not affected.
    Require(Kind = 'TemplateProcessing', 'post-processor ' + Kind);
    ReadTemplate(Processor);
  end;

begin
  var Processor := Root.GetValue('post_processor');
  if IsNull(Processor) then Exit;
  if Processor.GetValue<string>('type', '') = 'Sequence' then
  begin
    for var Step in Processor.GetValue<TJSONArray>('processors') do
      ReadProcessor(Step);
  end
  else
    ReadProcessor(Processor);
end;

function TAddedTokenizer.MatchAdded(const Text: string; Index: Integer): Integer;
begin
  // Leftmost-longest, as the HF added-vocabulary matcher.
  Result := -1;
  var Best := 0;
  for var I := 0 to High(FAddedNames) do
  begin
    var Name := FAddedNames[I];
    if (Length(Name) > Best) and (Index + Length(Name) - 1 <= Length(Text)) and
      (Text[Index] = Name[1]) and CompareMem(@Text[Index], @Name[1], Length(Name) * SizeOf(Char)) then
    begin
      Result := I;
      Best := Length(Name);
    end;
  end;
end;

function NFC(const Text: string): string;
begin
  if Text = '' then Exit('');
  var Size := NormalizeString(NormalizationC, PChar(Text), Length(Text), nil, 0);
  if Size <= 0 then RaiseLastOSError;
  // The estimate can be too small; Windows reports the size it needs.
  for var Attempt := 1 to 10 do
  begin
    SetLength(Result, Size);
    Size := NormalizeString(NormalizationC, PChar(Text), Length(Text), PChar(Result), Size);
    if Size > 0 then
    begin
      SetLength(Result, Size);
      Exit;
    end;
    if GetLastError <> ERROR_INSUFFICIENT_BUFFER then RaiseLastOSError;
    Size := -Size;
  end;
  raise EConvertError.Create('NFC normalization did not converge');
end;

procedure TAddedTokenizer.EncodeText(const Text: string; Output: TList<Integer>);
begin
  var Start := 1;
  var I := 1;
  while I <= Length(Text) do
  begin
    var Which := MatchAdded(Text, I);
    if Which < 0 then
    begin
      Inc(I);
      Continue;
    end;
    EncodeSpan(Copy(Text, Start, I - Start), Output);
    Output.Add(FAddedIDs[Which]);
    Inc(I, Length(FAddedNames[Which]));
    Start := I;
  end;
  EncodeSpan(Copy(Text, Start, MaxInt), Output);
end;

{ TQwen2Tokenizer }

procedure TQwen2Tokenizer.LoadVocabulary(const FileName: string);
begin
  if not FileName.EndsWith('.gguf', True) then
  begin
    inherited;
    Exit;
  end;
  var GG := TQwenGGUF.Create(FileName);
  try
    var Data := GG.Vocabulary;
    try
      FNFC := True;
      FSplit := TRegEx.Create(QwenPCRE, [roCompiled, roSingleLine]);
      ReadAddedTokens(Data);
      ReadVocabulary(Data, Data);
    finally
      Data.Free;
    end;
  finally
    GG.Free;
  end;
end;

procedure TQwen2Tokenizer.ReadPipeline(Root: TJSONObject);
begin
  var Normalizer := Root.GetValue('normalizer');
  FNFC := (Normalizer is TJSONObject) and (Normalizer.GetValue<string>('type', '') = 'NFC');
  Require(FNFC or IsNull(Normalizer), 'normalizer');

  Require(Root.GetValue<string>('pre_tokenizer.type') = 'Sequence', 'pre-tokenizer');
  var Steps := Root.GetValue<TJSONArray>('pre_tokenizer.pretokenizers');
  Require(Steps.Count = 2, 'pre-tokenizer length');
  var Split := Steps.Items[0];
  var ByteLevel := Steps.Items[1];
  Require((Split.GetValue<string>('type') = 'Split') and
    (Split.GetValue<string>('behavior') = 'Isolated') and
    not Split.GetValue<Boolean>('invert') and
    (Split.GetValue<string>('pattern.Regex') = QwenPattern), 'split pattern');
  Require((ByteLevel.GetValue<string>('type') = 'ByteLevel') and
    not ByteLevel.GetValue<Boolean>('add_prefix_space') and
    not ByteLevel.GetValue<Boolean>('use_regex') and
    (Root.GetValue<string>('decoder.type') = 'ByteLevel'), 'byte-level mapping');
  FSplit := TRegEx.Create(QwenPCRE, [roCompiled, roSingleLine]);
  ReadAddedTokens(Root);
  ReadPostProcessor(Root);
end;

procedure TQwen2Tokenizer.EncodeSpan(const Text: string; Output: TList<Integer>);
begin
  if Text = '' then Exit;
  if FNFC then
    SplitText(NFC(Text), Output)
  else
    SplitText(Text, Output);
end;

{ TLlamaTokenizer }

procedure TLlamaTokenizer.ReadPipeline(Root: TJSONObject);
begin
  // SmolLM2 form: Sequence[Digits(individual), ByteLevel(use_regex)].
  FDropMissingBytes := True;
  Require(IsNull(Root.GetValue('normalizer')), 'normalizer');
  Require(Root.GetValue<string>('pre_tokenizer.type') = 'Sequence', 'pre-tokenizer');
  var Steps := Root.GetValue<TJSONArray>('pre_tokenizer.pretokenizers');
  Require(Steps.Count = 2, 'pre-tokenizer length');
  var Digits := Steps.Items[0];
  var ByteLevel := Steps.Items[1];
  Require((Digits.GetValue<string>('type') = 'Digits') and
    Digits.GetValue<Boolean>('individual_digits'), 'digit split');
  Require((ByteLevel.GetValue<string>('type') = 'ByteLevel') and
    not ByteLevel.GetValue<Boolean>('add_prefix_space') and
    ByteLevel.GetValue<Boolean>('use_regex', True) and
    (Root.GetValue<string>('decoder.type') = 'ByteLevel'), 'byte-level mapping');
  FSplit := TRegEx.Create(GPT2PCRE, [roCompiled, roSingleLine]);
  // Rust char::is_numeric (Nd, Nl, No) is \p{N}: one digit, or a run of others.
  FDigits := TRegEx.Create('\p{N}|\P{N}+', [roCompiled, roSingleLine]);
  ReadAddedTokens(Root);
  ReadPostProcessor(Root);
end;

procedure TLlamaTokenizer.EncodeSpan(const Text: string; Output: TList<Integer>);
begin
  var Offset := 1;
  for var Match in FDigits.Matches(Text) do
  begin
    Require((Match.Index = Offset) and (Match.Length > 0), 'incomplete digit split');
    SplitText(Match.Value, Output);
    Inc(Offset, Match.Length);
  end;
  Require(Offset = Length(Text) + 1, 'unmatched input after digit split');
end;

{ TQwen2Model }

class function TQwen2Model.Tokenizer(const FileName: string): IInferenceTokenizer;
begin
  Result := TQwen2Tokenizer.Create(FileName);
end;

class function TQwen2Model.ModelType: string;
begin
  Result := 'qwen2';
end;

procedure TQwen2Model.ReadBiases(Config: TJSONObject);
begin
  FQKVBias := True;
  FOutputBias := False;
  FMlpBias := False;
end;

{ TLlamaModel }

class function TLlamaModel.Tokenizer(const FileName: string): IInferenceTokenizer;
begin
  Result := TLlamaTokenizer.Create(FileName);
end;

class function TLlamaModel.ModelType: string;
begin
  Result := 'llama';
end;

procedure TLlamaModel.ReadBiases(Config: TJSONObject);
begin
  // HF LlamaAttention: attention_bias covers q/k/v and o_proj alike.
  FQKVBias := Config.GetValue<Boolean>('attention_bias', False);
  FOutputBias := FQKVBias;
  var Mlp := Config.GetValue('mlp_bias');
  FMlpBias := not IsNull(Mlp) and Config.GetValue<Boolean>('mlp_bias');
end;

procedure TQwen2Model.ReadConfig(const FileName: string);
var
  Config: TJSONObject;

  function Dimension(const Key: string): Integer;
  var
    Value: Int64;
  begin
    if not (Config.GetValue(Key) is TJSONNumber) or
      not TryStrToInt64(Config.GetValue(Key).Value, Value) or
      (Value < 1) or (Value > MaxInt - 256) then
      raise EWeightFormat.Create('Invalid model dimension: ' + Key);
    Result := Value;
  end;

  function SpecialID(const Key: string): Integer;
  begin
    var Value := Config.GetValue(Key);
    if (Value = nil) or (Value is TJSONNull) then Exit(-1);
    if not (Value is TJSONNumber) or not TryStrToInt(Value.Value, Result)
      or (Result < 0) or (Result >= FVocab) then
      raise EWeightFormat.Create('Invalid ' + Key);
  end;

begin
  var Root: TJSONValue;
  if FStore is TQwenGGUF then Root := TQwenGGUF(FStore).Config
  else Root := TJSONObject.ParseJSONValue(TFile.ReadAllText(FileName));
  try
    if not (Root is TJSONObject) then
      raise EWeightFormat.Create('Invalid model configuration: ' + FileName);
    Config := TJSONObject(Root);
    if Config.GetValue<string>('model_type', '') <> ModelType then
      raise EWeightFormat.Create('Expected a ' + ModelType + ' model');
    FWidth := Dimension('hidden_size');
    FInner := Dimension('intermediate_size');
    FHeads := Dimension('num_attention_heads');
    FKVHeads := FHeads;
    if not IsNull(Config.GetValue('num_key_value_heads')) then
      FKVHeads := Dimension('num_key_value_heads');
    FLayerCount := Dimension('num_hidden_layers');
    FContext := Dimension('max_position_embeddings');
    FVocab := Dimension('vocab_size');
    FBosID := SpecialID('bos_token_id');
    FEosID := SpecialID('eos_token_id');
    if FStore is TQwenGGUF then
      FStopIDs := [FEosID, FBosID]; // Qwen2 ChatML im_end and endoftext.
    // HF: getattr(config, "head_dim", hidden_size // num_attention_heads).
    if not IsNull(Config.GetValue('head_dim')) then
      FHeadDim := Dimension('head_dim')
    else if FWidth mod FHeads <> 0 then
      raise EWeightFormat.Create('hidden_size and num_attention_heads must divide evenly')
    else
      FHeadDim := FWidth div FHeads;
    if FHeads mod FKVHeads <> 0 then
      raise EWeightFormat.Create('num_attention_heads must be a multiple of num_key_value_heads');
    ReadBiases(Config);
    if Odd(FHeadDim) then
      raise EWeightFormat.Create('RoPE requires an even head dimension');
    if Int64(FHeads) * FHeadDim > MaxInt - 256 then
      raise EWeightFormat.Create('Attention width exceeds CUDA indexing limits');
    FQWidth := FHeads * FHeadDim;
    FKVWidth := FKVHeads * FHeadDim;
    if Config.GetValue<string>('hidden_act', 'silu') <> 'silu' then
      raise EWeightFormat.Create('Unsupported hidden_act');
    var Scaling := Config.GetValue('rope_scaling');
    if (Scaling <> nil) and not (Scaling is TJSONNull) then
      raise EWeightFormat.Create('rope_scaling is not supported');
    if Config.GetValue<Boolean>('use_sliding_window', False) then
      raise EWeightFormat.Create('Sliding-window attention is not supported');
    FTied := Config.GetValue<Boolean>('tie_word_embeddings', False);
    FTheta := Config.GetValue<Double>('rope_theta', 10000.0);
    FEpsilon := Config.GetValue<Double>('rms_norm_eps', 1E-6);
    if (FEpsilon <= 0) or (FTheta <= 0) or IsInfinite(FTheta) or IsInfinite(FEpsilon) then
      raise EWeightFormat.Create('Invalid rms_norm_eps or rope_theta');
    if (FHeadDim > 65535 * 128) or (Int64(FContext) * FKVWidth > High(Int64) div SizeOf(Single)) then
      raise EWeightFormat.Create('Model exceeds CUDA indexing limits');
    FCausal := 1;
  finally
    Root.Free;
  end;
end;

procedure TQwen2Model.CheckVocabulary(TokenizerSize: Integer);
begin
  // Qwen pads the embedding matrix (151,936 rows) beyond the tokenizer
  // (151,665 IDs). The runner samples only IDs the tokenizer can decode.
  if (TokenizerSize < 1) or (TokenizerSize > FVocab) then
    raise EWeightFormat.CreateFmt('Vocabulary mismatch: tokenizer has %d IDs, model has %d rows',
      [TokenizerSize, FVocab]);
end;

function TQwen2Model.Optional(Present: Boolean; const Name: string; Rows: Integer): TDevicePtr;
begin
  Result := 0;
  if Present then
    Result := Upload(Name, Rows)
  else if HasWeight(Name) then
    raise EWeightFormat.Create('Unexpected tensor for this configuration: ' + Name);
end;

procedure TQwen2Model.Bind;
begin
  // Llama without biases has nine tensors per layer.
  if FLayerCount > Length(FStore.Names) div 9 then
    raise EWeightFormat.Create('Too few tensors for configured layer count');
  FEmbedding := Matrix('model.embed_tokens.weight', FVocab, FWidth);
  FFinalNorm := Upload('model.norm.weight', FWidth);
  if HasWeight('lm_head.weight') then
    FHead := Matrix('lm_head.weight', FVocab, FWidth)
  else if FTied then
    FHead := FEmbedding
  else
    raise EWeightFormat.Create('Missing lm_head.weight');

  SetLength(FLayers, FLayerCount);
  var CacheBytes := Int64(FContext) * FKVWidth * SizeOf(Single);
  for var I := 0 to High(FLayers) do
  begin
    var Prefix := 'model.layers.' + IntToStr(I) + '.';
    var Attn := Prefix + 'self_attn.';
    var Mlp := Prefix + 'mlp.';
    var Layer: TLayer;
    Layer.InputNorm := Upload(Prefix + 'input_layernorm.weight', FWidth);
    Layer.PostNorm := Upload(Prefix + 'post_attention_layernorm.weight', FWidth);
    // HF Linear stores [outputs, inputs], the CUDA projection order.
    Layer.QKV := ProjectionGroup([Attn + 'q_proj', Attn + 'k_proj', Attn + 'v_proj'],
      [FQWidth, FKVWidth, FKVWidth], FWidth, FQKVBias);
    Layer.O := Matrix(Attn + 'o_proj.weight', FWidth, FQWidth);
    Layer.OBias := Optional(FOutputBias, Attn + 'o_proj.bias', FWidth);
    Layer.GateUp := ProjectionGroup([Mlp + 'gate_proj', Mlp + 'up_proj'],
      [FInner, FInner], FWidth, FMlpBias);
    Layer.Down := Matrix(Mlp + 'down_proj.weight', FWidth, FInner);
    Layer.DownBias := Optional(FMlpBias, Mlp + 'down_proj.bias', FWidth);
    Layer.Keys := FGPU.Allocate(CacheBytes);
    Layer.Values := FGPU.Allocate(CacheBytes);
    FLayers[I] := Layer;
  end;
  FEmbedKernel := FGPU.Kernel('native_embed');
  FLinearKernel := FGPU.Kernel('native_linear');
  FFusedKernel := FGPU.Kernel('native_group');
  FPrefillKernel := FGPU.Kernel('native_prefill');
  FNormKernel := FGPU.Kernel('qwen_rms_norm');
  FRopeKernel := FGPU.Kernel('qwen_rope');
  FAttentionKernel := FGPU.Kernel('qwen_attention');
  FMultiplyKernel := FGPU.Kernel('qwen_multiply');
end;

procedure TQwen2Model.Reserve(Rows, LogitRows: Integer);
begin
  var Stride := UInt64(Rows) * SizeOf(Single);
  var Bytes := Stride * (1 + 2 * UInt64(FWidth) + 2 * UInt64(FQWidth) + 2 * UInt64(FInner))
    + UInt64(LogitRows) * Cardinal(FVocab) * SizeOf(Single);
  if Bytes > FCapacityBytes then
  begin
    FCapacityBytes := 0;
    FGPU.Release(FScratch);
    FScratch := FGPU.Allocate(Bytes);
    FCapacityBytes := Bytes;
  end;
  FIds := FScratch;
  FX := FIds + Stride;
  FNorm := FX + Stride * Cardinal(FWidth);
  FQuery := FNorm + Stride * Cardinal(FWidth);
  FAttention := FQuery + Stride * Cardinal(FQWidth);
  FGate := FAttention + Stride * Cardinal(FQWidth);
  FUp := FGate + Stride * Cardinal(FInner);
  FLogits := FUp + Stride * Cardinal(FInner);
end;

procedure TQwen2Model.Normalize(Gain, Source, Dest: TDevicePtr; Rows: Integer);
begin
  FGPU.Launch(FNormKernel, Rows, 1, 1, [@Source, @Dest, @Gain, @FWidth, @FEpsilon]);
end;

procedure TQwen2Model.Project(const Weight: TDeviceMatrix; Bias, Source, Dest: TDevicePtr; Rows, Inputs, Outputs: Integer;
  Activation: TActivation; Residual: Boolean);
begin
  var Kind := Integer(Activation);
  var AddResidual := Integer(Residual);
  if Rows > 1 then
  begin
    var Empty: TDevicePtr := 0;
    var Zero := 0;
    FGPU.Launch(FPrefillKernel, (Outputs + 3) div 4, (Rows + 31) div 32, 1,
      [@Source, @Weight.Data, @Bias, @Dest, @Empty, @Empty, @Inputs, @Outputs, @Zero,
       @Outputs, @Kind, @Weight.Format, @Rows, @AddResidual]);
    Exit;
  end;
  FGPU.Launch(FLinearKernel, (Outputs + 3) div 4, Rows, 1,
    [@Source, @Weight.Data, @Bias, @Dest, @Inputs, @Outputs, @Kind, @AddResidual, @Weight.Format]);
end;


procedure TQwen2Model.ProjectGroup(const Group: TProjectionGroup; A, B, C: TDevicePtr;
  Rows, FirstWidth, OtherWidth: Integer; Activation: TActivation);
begin
  if not Group.Fused then
  begin
    Project(Group.Weights[0], Group.Biases[0], FNorm, A, Rows, FWidth, FirstWidth, Activation);
    Project(Group.Weights[1], Group.Biases[1], FNorm, B, Rows, FWidth, OtherWidth);
    if C <> 0 then Project(Group.Weights[2], Group.Biases[2], FNorm, C, Rows, FWidth, OtherWidth);
    Exit;
  end;
  var Outputs := FirstWidth + OtherWidth;
  if C <> 0 then Inc(Outputs, OtherWidth);
  var Kind := Integer(Activation);
  if Rows > 1 then
  begin
    var Zero := 0;
    FGPU.Launch(FPrefillKernel, (Outputs + 3) div 4, (Rows + 31) div 32, 1,
      [@FNorm, @Group.Weights[0].Data, @Group.Biases[0], @A, @B, @C, @FWidth,
       @FirstWidth, @OtherWidth, @Outputs, @Kind, @Group.Weights[0].Format, @Rows, @Zero]);
    Exit;
  end;
  FGPU.Launch(FFusedKernel, (Outputs + 3) div 4, Rows, 1,
    [@FNorm, @Group.Weights[0].Data, @Group.Biases[0], @A, @B, @C, @FWidth,
     @FirstWidth, @OtherWidth, @Outputs, @Kind, @Group.Weights[0].Format]);
end;

procedure TQwen2Model.Block(const Layer: TLayer; Rows: Integer);
begin
  Normalize(Layer.InputNorm, FX, FNorm, Rows);
  var Offset := UInt64(FPosition) * Cardinal(FKVWidth) * SizeOf(Single);
  var NewKeys := Layer.Keys + Offset;
  var NewValues := Layer.Values + Offset;
  ProjectGroup(Layer.QKV, FQuery, NewKeys, NewValues, Rows, FQWidth, FKVWidth, daNone);
  FGPU.Launch(FRopeKernel, Rows, 1, 1,
    [@FQuery, @NewKeys, @FHeads, @FKVHeads, @FHeadDim, @FPosition, @FTheta]);
  FGPU.Launch(FAttentionKernel, FHeads, Rows, (FHeadDim + 127) div 128,
    [@FQuery, @Layer.Keys, @Layer.Values, @FAttention, @FHeads, @FKVHeads, @FHeadDim, @FPosition]);
  Project(Layer.O, Layer.OBias, FAttention, FX, Rows, FQWidth, FWidth, daNone, True);

  Normalize(Layer.PostNorm, FX, FNorm, Rows);
  ProjectGroup(Layer.GateUp, FGate, FUp, 0, Rows, FInner, FInner, daSilu);
  var Count := UInt64(Rows) * Cardinal(FInner);
  FGPU.Launch(FMultiplyKernel, (Count + 127) div 128, 1, 1, [@FGate, @FUp, @Count]);
  Project(Layer.Down, Layer.DownBias, FGate, FX, Rows, FInner, FWidth, daNone, True);
end;

function TQwen2Model.Forward(const Tokens: array of Integer; LastOnly: Boolean): TArray<Single>;
begin
  if (Length(Tokens) = 0) or (Length(Tokens) > 65535) or
    (Length(Tokens) > FContext - FPosition) then
    raise EArgumentException.Create('Empty input or context limit exceeded');
  for var ID in Tokens do
    if (ID < 0) or (ID >= FVocab) then
      raise EArgumentException.CreateFmt('Token ID outside vocabulary: %d', [ID]);

  var Rows := Integer(Length(Tokens));
  var LogitRows := Rows;
  if LastOnly then LogitRows := 1;
  FGPU.Enter;
  try
    Reserve(Rows, LogitRows);
    FGPU.Upload(FIds, @Tokens[0], Rows * SizeOf(Integer));
    FGPU.Launch(FEmbedKernel, Rows, 1, 1,
      [@FIds, @FEmbedding.Data, @FX, @FWidth, @FEmbedding.Format]);
    for var Layer in FLayers do
    begin
      Block(Layer, Rows);
      if Assigned(LayerTrace) then
      begin
        var Buffer: TArray<Single>;
        SetLength(Buffer, Int64(Rows) * FWidth);
        FGPU.Download(@Buffer[0], FX, Length(Buffer) * SizeOf(Single));
        LayerTrace.WriteBuffer(Buffer[0], Length(Buffer) * SizeOf(Single));
      end;
    end;
    var Last := FX + UInt64(Rows - LogitRows) * Cardinal(FWidth) * SizeOf(Single);
    Normalize(FFinalNorm, Last, FNorm, LogitRows);
    Project(FHead, 0, FNorm, FLogits, LogitRows, FWidth, FVocab);
    SetLength(Result, Int64(LogitRows) * FVocab);
    FGPU.Download(@Result[0], FLogits, Length(Result) * SizeOf(Single));
    Inc(FPosition, Rows);
  finally
    FGPU.Leave;
  end;
end;

end.
