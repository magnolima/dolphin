unit PascalGPT.Inference.Model;

{ One sequence per model. Forward appends a prompt or a chunk to
  the cache. Request LastOnly for generation or all rows for parity checks. }

interface

uses
  System.SysUtils, System.JSON, PascalGPT.Inference.CUDA, PascalGPT.Inference.Weights,
  PascalGPT.Inference.Tokenizer;

type
  TActivation = (daNone, daGeluNew, daRelu, daSilu, daLeakyRelu, daElu, daSelu);

  // Resident matrix storage matches the source. Vectors stay in FP32.
  TDeviceMatrix = record
    Data: TDevicePtr;
    Format: Integer; // import_weight codes: F32, F16, BF16, Q8_0
  end;

  TProjectionGroup = record
    Fused: Boolean;
    Weights: array[0..2] of TDeviceMatrix;
    Biases: array[0..2] of TDevicePtr;
  end;

  TInferenceModel = class abstract
  private
    procedure ReadStopIDs(const FileName: string; TokenizerSize: Integer);
  protected
    FGPU: TInferenceCUDA;
    FVocab, FContext, FPosition, FBosID, FEosID, FCausal: Integer;
    FStopIDs: TArray<Integer>;
    FStore: TTensorStore; // Borrowed views expire after Bind.
    FBound: Integer;
    function HasWeight(const Name: string): Boolean;
    function Matrix(const Name: string; Rows, Cols: Integer): TDeviceMatrix;
    function CheckedTensor(const Name: string; Rows, Cols: Integer): TTensorView;
    function Upload(const Name: string; Rows: Integer; Cols: Integer = 0;
      Transpose: Boolean = False; Dest: TDevicePtr = 0): TDevicePtr;
    function ProjectionGroup(const Names: array of string; const Widths: array of Integer;
      Inputs: Integer; HasBias: Boolean): TProjectionGroup;
    procedure ReadConfig(const FileName: string); virtual; abstract;
    class function ReadsGenerationConfig: Boolean; virtual;
    procedure CheckVocabulary(TokenizerSize: Integer); virtual;
    procedure Bind; virtual; abstract;
  public
    constructor Create(const ModelPath, PTXFile: string; TokenizerSize: Integer = 0);
    destructor Destroy; override;
    class function Tokenizer(const FileName: string): IInferenceTokenizer; virtual; abstract;
    procedure Reset; virtual;
    function Forward(const Tokens: array of Integer; LastOnly: Boolean = False): TArray<Single>; virtual; abstract;
    property Position: Integer read FPosition;
    function SupportsCache: Boolean;
    function IsStopToken(ID: Integer): Boolean;
    property ContextLength: Integer read FContext;
    property VocabSize: Integer read FVocab;
    property BosID: Integer read FBosID;
    property EosID: Integer read FEosID;
  end;

  TLayerNormModel = class abstract(TInferenceModel)
  private type
    TParams = record
      Weight, Bias: TDevicePtr;
    end;
    TLayer = record
      Norm1, Norm2, Q, K, V, O, W1, W2: TParams;
      Keys, Values: TDevicePtr;
    end;
  private
    FEmbedKernel, FNormKernel, FLinearKernel, FRopeKernel, FAttentionKernel: Pointer;
    FWidth, FInner, FHeads, FHeadDim, FLayerCount: Integer;
    FEpsilon, FTheta: Single;
    FAbsolute: Integer;
    FPreNorm, FRope, FBias: Boolean;
    FActivation: TActivation;
    FEmbedding, FPositions: TDevicePtr;
    FFinalNorm, FHead: TParams;
    FLayers: TArray<TLayer>;
    FScratch, FIds, FX, FNorm, FQuery, FAttention, FHidden, FLogits: TDevicePtr;
    FCapacityBytes: UInt64;
    function Params(const Prefix: string; Rows: Integer; Cols: Integer = 0): TParams;
    procedure Configure(Config: TJSONObject); virtual; abstract;
    procedure BindWeights; virtual; abstract;
    procedure Reserve(Rows, LogitRows: Integer);
    procedure Normalize(const Params: TParams; Dest: TDevicePtr; Rows: Integer; FirstRow: Integer = 0);
    procedure Project(const Params: TParams; Source, Dest: TDevicePtr;
      Rows, Inputs, Outputs: Integer; Activation: TActivation = daNone;
      Residual: Boolean = False);
    procedure Block(const Layer: TLayer; Rows: Integer);
  protected
    procedure ReadConfig(const FileName: string); override;
    procedure Bind; override;
  public
    function Forward(const Tokens: array of Integer; LastOnly: Boolean = False): TArray<Single>; override;
  end;

  TDolphinModel = class(TLayerNormModel)
  private
    procedure Configure(Config: TJSONObject); override;
    procedure BindWeights; override;
  protected
    class function ReadsGenerationConfig: Boolean; override;
  public
    class function Tokenizer(const FileName: string): IInferenceTokenizer; override;
  end;

  TGPT2Model = class(TLayerNormModel)
  private
    FTied: Boolean;
    procedure Configure(Config: TJSONObject); override;
    procedure BindWeights; override;
  public
    class function Tokenizer(const FileName: string): IInferenceTokenizer; override;
  end;

  TInferenceModelClass = class of TInferenceModel;

function ModelClassFor(const ModelPath: string): TInferenceModelClass;

implementation

uses
  System.IOUtils, System.Math, System.Generics.Collections,
  PascalGPT.IO.SafeTensors.Mapped, PascalGPT.Inference.GGUF, PascalGPT.Inference.Qwen2;

function ModelClassFor(const ModelPath: string): TInferenceModelClass;
begin
  var Folder := ExpandFileName(ModelPath);
  if Folder.EndsWith('.gguf', True) then Exit(TQwen2Model);
  if not DirectoryExists(Folder) then Folder := ExtractFilePath(Folder);
  var Root := TJSONObject.ParseJSONValue(TFile.ReadAllText(TPath.Combine(Folder, 'config.json')));
  try
    if not (Root is TJSONObject) then
      raise EWeightFormat.Create('Invalid config.json');
    var Kind := Root.GetValue<string>('model_type', '');
    if Kind = 'pascalgpt' then Exit(TDolphinModel);
    if Kind = 'gpt2' then Exit(TGPT2Model);
    if Kind = 'qwen2' then Exit(TQwen2Model);
    if Kind = 'llama' then Exit(TLlamaModel);
    raise EWeightFormat.Create('Unsupported model_type: ' + Kind);
  finally
    Root.Free;
  end;
end;

class function TInferenceModel.ReadsGenerationConfig: Boolean;
begin
  Result := True;
end;

class function TDolphinModel.ReadsGenerationConfig: Boolean;
begin
  Result := False;
end;

class function TDolphinModel.Tokenizer(const FileName: string): IInferenceTokenizer;
begin
  Result := TDolphinTokenizer.Create(FileName);
end;

class function TGPT2Model.Tokenizer(const FileName: string): IInferenceTokenizer;
begin
  Result := TGPT2Tokenizer.Create(FileName);
end;

function ParseActivation(const Name: string): TActivation;
begin
  if Name = 'gelu_new' then Exit(daGeluNew);
  if Name = 'relu' then Exit(daRelu);
  if (Name = 'silu') or (Name = 'swish') then Exit(daSilu);
  if Name = 'leaky_relu' then Exit(daLeakyRelu);
  if Name = 'elu' then Exit(daElu);
  if Name = 'selu' then Exit(daSelu);
  raise EWeightFormat.Create('Unsupported activation: ' + Name);
end;

procedure TLayerNormModel.ReadConfig(const FileName: string);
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
    if Value = nil then Exit(-1); // Weight-only parity fixtures omit token IDs.
    if not (Value is TJSONNumber) or not TryStrToInt(Value.Value, Result)
      or (Result < 0) or (Result >= FVocab) then
      raise EWeightFormat.Create('Invalid ' + Key);
  end;

begin
  var Root := TJSONObject.ParseJSONValue(TFile.ReadAllText(FileName));
  try
    if not (Root is TJSONObject) then
      raise EWeightFormat.Create('Invalid model configuration: ' + FileName);
    Config := TJSONObject(Root);
    FWidth := Dimension('n_embd');
    if (Config.GetValue('n_inner') = nil) or (Config.GetValue('n_inner') is TJSONNull) then
    begin
      if FWidth > MaxInt div 4 then raise EWeightFormat.Create('Invalid feed-forward width');
      FInner := 4 * FWidth;
    end
    else
      FInner := Dimension('n_inner');
    FHeads := Dimension('n_head');
    FLayerCount := Dimension('n_layer');
    FContext := Dimension('n_positions');
    FVocab := Dimension('vocab_size');
    FBosID := SpecialID('bos_token_id');
    FEosID := SpecialID('eos_token_id');
    if FWidth mod FHeads <> 0 then
      raise EWeightFormat.Create('n_embd must be divisible by n_head');
    FHeadDim := FWidth div FHeads;
    FActivation := ParseActivation(Config.GetValue<string>('activation_function', 'gelu_new'));
    Configure(Config);
    FEpsilon := Config.GetValue<Double>('layer_norm_epsilon', 1E-5);
    if (FEpsilon <= 0) or (FTheta <= 0) or IsInfinite(FTheta) or IsInfinite(FEpsilon) then
      raise EWeightFormat.Create('Invalid layer_norm_epsilon or rope_theta');
    if FRope and (Odd(FHeadDim) or
      (Config.GetValue<string>('pascalgpt_rope_layout', 'interleaved') <> 'interleaved')) then
      raise EWeightFormat.Create('Dolphin RoPE requires interleaved pairs and an even head dimension');
    if (FHeadDim > 65535 * 128) or (Int64(FContext) * FWidth > High(Int64) div SizeOf(Single)) then
      raise EWeightFormat.Create('Model exceeds CUDA indexing limits');
  finally
    Root.Free;
  end;
end;

procedure TDolphinModel.Configure(Config: TJSONObject);
begin
  if Config.GetValue<string>('model_type', '') <> 'pascalgpt' then
    raise EWeightFormat.Create('Expected a Dolphin (pascalgpt) export');
  FPreNorm := Config.GetValue<Boolean>('pascalgpt_use_prenorm', True);
  FCausal := Ord(Config.GetValue<Boolean>('pascalgpt_use_causal_mask', True));
  FBias := Config.GetValue<Boolean>('use_bias', True);
  FRope := Config.GetValue<Boolean>('pascalgpt_use_rope', False);
  FAbsolute := Ord(Config.GetValue<Boolean>('pascalgpt_use_absolute_pe', not FRope));
  FTheta := Config.GetValue<Double>('rope_theta', 10000.0);
end;

procedure TGPT2Model.Configure(Config: TJSONObject);
begin
  if (Config.GetValue<string>('model_type', '') <> 'gpt2') or
    not Config.GetValue<Boolean>('scale_attn_weights', True) or
    Config.GetValue<Boolean>('scale_attn_by_inverse_layer_idx', False) or
    Config.GetValue<Boolean>('add_cross_attention', False) or (FWidth > MaxInt div 3) then
    raise EWeightFormat.Create('Unsupported GPT-2 attention configuration');
  FTied := Config.GetValue<Boolean>('tie_word_embeddings', True);
  FPreNorm := True;
  FCausal := 1;
  FBias := True;
  FTheta := 10000;
end;

procedure TInferenceModel.CheckVocabulary(TokenizerSize: Integer);
begin
  if TokenizerSize <> FVocab then
    raise EWeightFormat.CreateFmt('Vocabulary mismatch: tokenizer has %d IDs, model expects %d',
      [TokenizerSize, FVocab]);
end;

procedure TInferenceModel.ReadStopIDs(const FileName: string; TokenizerSize: Integer);

  function StopID(Value: TJSONValue): Integer;
  begin
    if not (Value is TJSONNumber) or not TryStrToInt(Value.Value, Result) or
      (Result < 0) or (Result >= FVocab) or ((TokenizerSize > 0) and (Result >= TokenizerSize)) then
      raise EWeightFormat.Create('Invalid eos_token_id in generation_config.json');
  end;

begin
  // A Hugging Face generation config can override the model's scalar EOS.
  // Keep sampling under CLI control, including raw argmax for --greedy.
  if not FileExists(FileName) then Exit;
  var Root := TJSONObject.ParseJSONValue(TFile.ReadAllText(FileName, TEncoding.UTF8));
  try
    if not (Root is TJSONObject) then
      raise EWeightFormat.Create('Invalid generation_config.json');
    var Value := TJSONObject(Root).GetValue('eos_token_id');
    if (Value = nil) or (Value is TJSONNull) then Exit;
    if Value is TJSONArray then
    begin
      var List := TJSONArray(Value);
      if List.Count = 0 then
        raise EWeightFormat.Create('Empty eos_token_id in generation_config.json');
      SetLength(FStopIDs, List.Count);
      for var I := 0 to List.Count - 1 do
        FStopIDs[I] := StopID(List.Items[I]);
    end
    else
      FStopIDs := TArray<Integer>.Create(StopID(Value));
  finally
    Root.Free;
  end;
end;

constructor TInferenceModel.Create(const ModelPath, PTXFile: string; TokenizerSize: Integer);
var
  FileName: string;
begin
  inherited Create;
  FileName := ModelPath;
  if DirectoryExists(ModelPath) then
  begin
    FileName := TPath.Combine(ModelPath, 'model.safetensors');
    if not FileExists(FileName) then
      FileName := FileName + '.index.json';
  end;
  if FileName.EndsWith('.gguf', True) then FStore := TQwenGGUF.Create(FileName);
  try
    ReadConfig(TPath.Combine(ExtractFilePath(FileName), 'config.json'));
    if TokenizerSize <> 0 then
    begin
      CheckVocabulary(TokenizerSize);
      if (FBosID >= TokenizerSize) or (FEosID >= TokenizerSize) then
        raise EWeightFormat.Create('Special token ID outside tokenizer vocabulary');
    end;
    if (FStore = nil) and ReadsGenerationConfig then
      ReadStopIDs(TPath.Combine(ExtractFilePath(FileName), 'generation_config.json'), TokenizerSize);
    if FStore = nil then FStore := TMappedSafeTensors.Create(FileName);
    FGPU := TInferenceCUDA.Create(PTXFile);
    FGPU.Enter;
    try
      Bind;
      if FBound <> Length(FStore.Names) then
        raise EWeightFormat.Create('Unexpected extra tensors in model export');
    finally
      FGPU.Leave;
    end;
  finally
    FreeAndNil(FStore);
  end;
end;

destructor TInferenceModel.Destroy;
begin
  FGPU.Free;
  inherited;
end;

function TInferenceModel.HasWeight(const Name: string): Boolean;
begin
  if FStore is TQwenGGUF then Exit(FStore.Contains(TQwenGGUF.WeightName(Name)));
  Result := FStore.Contains(Name);
end;

function TInferenceModel.CheckedTensor(const Name: string; Rows, Cols: Integer): TTensorView;
begin
  var View: TTensorView;
  var RowAxis := 0;
  if FStore is TQwenGGUF then
  begin
    View := FStore.Tensor(TQwenGGUF.WeightName(Name));
    RowAxis := Ord(Cols <> 0); // GGUF stores the fastest axis first.
  end
  else View := FStore.Tensor(Name);
  if (Length(View.Shape) <> 1 + Ord(Cols <> 0)) or (View.Shape[RowAxis] <> Rows)
    or ((Cols <> 0) and (View.Shape[1 - RowAxis] <> Cols)) then
    raise EWeightFormat.Create('Tensor shape mismatch: ' + View.Name);
  Inc(FBound);
  Result := View;
end;

function StorageFormat(const DType: string): Integer;
begin
  if DType = 'F32' then Exit(0);
  if DType = 'F16' then Exit(1);
  if DType = 'BF16' then Exit(2);
  if DType = 'Q8_0' then Exit(3);
  raise EWeightFormat.Create('Unsupported weight type: ' + DType);
end;

function TInferenceModel.Matrix(const Name: string; Rows, Cols: Integer): TDeviceMatrix;
begin
  var View := CheckedTensor(Name, Rows, Cols);
  Result.Format := StorageFormat(View.DType);
  if (Result.Format = 3) and (Cols mod 32 <> 0) then
    raise EWeightFormat.Create('Q8_0 requires complete blocks per row');
  Result.Data := FGPU.Allocate(View.ByteSize);
  FGPU.Upload(Result.Data, View.Data, View.ByteSize);
end;

// All projections share the same input. Validate every tensor before choosing
// contiguous storage. Mixed formats retain one allocation and launch per part.
function TInferenceModel.ProjectionGroup(const Names: array of string; const Widths: array of Integer;
  Inputs: Integer; HasBias: Boolean): TProjectionGroup;
var
  Views: array[0..2] of TTensorView;
begin
  Result := Default(TProjectionGroup);
  if (Length(Names) <> Length(Widths)) or not (Length(Names) in [2, 3]) then
    raise EArgumentException.Create('Expected two or three projections');
  Result.Fused := True;
  var Bytes: Int64 := 0;
  var Outputs: Int64 := 0;
  for var I := 0 to High(Names) do
  begin
    Views[I] := CheckedTensor(Names[I] + '.weight', Widths[I], Inputs);
    Result.Weights[I].Format := StorageFormat(Views[I].DType);
    if (Result.Weights[I].Format = 3) and (Inputs mod 32 <> 0) then
      raise EWeightFormat.Create('Q8_0 requires complete blocks per row');
    Inc(Bytes, Views[I].ByteSize);
    Inc(Outputs, Widths[I]);
    if Views[I].DType <> Views[0].DType then Result.Fused := False;
  end;
  if Outputs > MaxInt - 3 then Result.Fused := False;
  var Data: TDevicePtr := 0;
  var Bias: TDevicePtr;
  Bias := 0;
  if Result.Fused then
  begin
    Data := FGPU.Allocate(Bytes);
    if HasBias then Bias := FGPU.Allocate(Outputs * SizeOf(Single));
  end;
  for var I := 0 to High(Names) do
  begin
    if not Result.Fused then Data := FGPU.Allocate(Views[I].ByteSize);
    Result.Weights[I].Data := Data;
    FGPU.Upload(Data, Views[I].Data, Views[I].ByteSize);
    if HasBias then
      Result.Biases[I] := Upload(Names[I] + '.bias', Widths[I], 0, False, Bias);
    if Result.Fused then
    begin
      Inc(Data, Views[I].ByteSize);
      if HasBias then Inc(Bias, Int64(Widths[I]) * SizeOf(Single));
    end;
  end;
end;

function TInferenceModel.Upload(const Name: string; Rows, Cols: Integer; Transpose: Boolean;
  Dest: TDevicePtr): TDevicePtr;
begin
  var View := CheckedTensor(Name, Rows, Cols);
  if (View.DType = 'F32') and not Transpose then
  begin
    Result := Dest;
    if Result = 0 then Result := FGPU.Allocate(View.ByteSize);
    FGPU.Upload(Result, View.Data, View.ByteSize);
    Exit;
  end;

  var Kind := StorageFormat(View.DType);
  if Cols = 0 then Cols := 1;
  var Elements := Int64(Rows) * Cols;
  if Elements > Int64(MaxInt) * 128 then
    raise EWeightFormat.Create('Tensor exceeds conversion grid: ' + Name);
  Result := Dest;
  if Result = 0 then Result := FGPU.Allocate(Elements * SizeOf(Single));
  var Raw := FGPU.Allocate(View.ByteSize);
  try
    FGPU.Upload(Raw, View.Data, View.ByteSize);
    var Flip := Integer(Transpose);
    FGPU.Launch(FGPU.Kernel('import_weight'), (Elements + 127) div 128, 1, 1,
      [@Raw, @Result, @Rows, @Cols, @Kind, @Flip]);
  finally
    FGPU.Release(Raw);
  end;
end;

function TLayerNormModel.Params(const Prefix: string; Rows, Cols: Integer): TParams;
begin
  // Linear matrices and layer norm vectors already have CUDA row order.
  Result.Weight := Upload(Prefix + '.weight', Rows, Cols);
  Result.Bias := 0;
  if (Cols = 0) or FBias then
    Result.Bias := Upload(Prefix + '.bias', Rows);
end;

procedure TLayerNormModel.Bind;
begin
  if FLayerCount > Length(FStore.Names) div 10 then
    raise EWeightFormat.Create('Too few tensors for configured layer count');
  SetLength(FLayers, FLayerCount);
  BindWeights;
  FNormKernel := FGPU.Kernel('layer_norm');
  FLinearKernel := FGPU.Kernel('linear');
  FRopeKernel := FGPU.Kernel('rope');
  FAttentionKernel := FGPU.Kernel('attention');
  if FPositions <> 0 then FEmbedKernel := FGPU.Kernel('learned_embed')
  else FEmbedKernel := FGPU.Kernel('embed');
  var CacheBytes := Int64(FContext) * FWidth * SizeOf(Single);
  for var I := 0 to High(FLayers) do
  begin
    FLayers[I].Keys := FGPU.Allocate(CacheBytes);
    FLayers[I].Values := FGPU.Allocate(CacheBytes);
  end;
end;

procedure TDolphinModel.BindWeights;
begin
  FEmbedding := Upload('model.embed_tokens.weight', FVocab, FWidth);
  FFinalNorm := Params('model.final_layer_norm', FWidth);
  FHead := Params('model.lm_head', FVocab, FWidth);
  for var I := 0 to High(FLayers) do
  begin
    var Prefix := 'model.layers.' + IntToStr(I) + '.';
    var Attn := Prefix + 'self_attn.';
    FLayers[I].Norm1 := Params(Prefix + 'input_layernorm', FWidth);
    FLayers[I].Norm2 := Params(Prefix + 'post_attention_layernorm', FWidth);
    FLayers[I].Q := Params(Attn + 'q_proj', FWidth, FWidth);
    FLayers[I].K := Params(Attn + 'k_proj', FWidth, FWidth);
    FLayers[I].V := Params(Attn + 'v_proj', FWidth, FWidth);
    FLayers[I].O := Params(Attn + 'o_proj', FWidth, FWidth);
    FLayers[I].W1 := Params(Prefix + 'mlp.w1', FInner, FWidth);
    FLayers[I].W2 := Params(Prefix + 'mlp.w2', FWidth, FInner);
  end;
end;

procedure TGPT2Model.BindWeights;

  function Conv1D(const Name: string; Inputs, Outputs: Integer): TParams;
  begin
    Result.Weight := Upload(Name + '.weight', Inputs, Outputs, True);
    Result.Bias := Upload(Name + '.bias', Outputs);
  end;

begin
  // GPT2Model saves unprefixed keys. GPT2LMHeadModel uses transformer.*.
  var Base := '';
  if FStore.Contains('transformer.wte.weight') then Base := 'transformer.';
  FEmbedding := Upload(Base + 'wte.weight', FVocab, FWidth);
  FPositions := Upload(Base + 'wpe.weight', FContext, FWidth);
  FFinalNorm := Params(Base + 'ln_f', FWidth);
  if FStore.Contains('lm_head.weight') or not FTied then
    FHead.Weight := Upload('lm_head.weight', FVocab, FWidth)
  else
    FHead.Weight := FEmbedding;

  var BiasStride := UInt64(FWidth) * SizeOf(Single);
  var WeightStride := BiasStride * Cardinal(FWidth);
  for var I := 0 to High(FLayers) do
  begin
    var Prefix := Base + 'h.' + IntToStr(I) + '.';
    var Attn := Prefix + 'attn.';
    // Older checkpoints serialize a fixed lower-triangular causal mask.
    // The attention kernel enforces the same boundary at each query.
    if FStore.Contains(Attn + 'bias') then
    begin
      var Mask := FStore.Tensor(Attn + 'bias');
      if (Length(Mask.Shape) <> 4) or (Mask.Shape[0] <> 1) or (Mask.Shape[1] <> 1)
        or (Mask.Shape[2] <> FContext) or (Mask.Shape[3] <> FContext) then
        raise EWeightFormat.Create('Invalid GPT-2 attention mask: ' + Mask.Name);
      Inc(FBound);
    end;
    FLayers[I].Norm1 := Params(Prefix + 'ln_1', FWidth);
    FLayers[I].Norm2 := Params(Prefix + 'ln_2', FWidth);
    // Transposing [width, 3*width] yields contiguous Q, K, V row groups.
    var QKV := Conv1D(Attn + 'c_attn', FWidth, 3 * FWidth);
    FLayers[I].Q := QKV;
    FLayers[I].K.Weight := QKV.Weight + WeightStride;
    FLayers[I].V.Weight := QKV.Weight + 2 * WeightStride;
    FLayers[I].K.Bias := QKV.Bias + BiasStride;
    FLayers[I].V.Bias := QKV.Bias + 2 * BiasStride;
    FLayers[I].O := Conv1D(Attn + 'c_proj', FWidth, FWidth);
    FLayers[I].W1 := Conv1D(Prefix + 'mlp.c_fc', FWidth, FInner);
    FLayers[I].W2 := Conv1D(Prefix + 'mlp.c_proj', FInner, FWidth);
  end;
end;

procedure TLayerNormModel.Reserve(Rows, LogitRows: Integer);
begin
  // Grid Y limits a single call to 65535 rows. All products below fit Int64.
  var Stride := UInt64(Rows) * SizeOf(Single);
  var WidthBytes := Stride * Cardinal(FWidth);
  var Bytes := Stride + 4 * WidthBytes + Stride * Cardinal(FInner)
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
  FNorm := FX + WidthBytes;
  FQuery := FNorm + WidthBytes;
  FAttention := FQuery + WidthBytes;
  FHidden := FAttention + WidthBytes;
  FLogits := FHidden + Stride * Cardinal(FInner);
end;

procedure TLayerNormModel.Normalize(const Params: TParams; Dest: TDevicePtr; Rows, FirstRow: Integer);
begin
  var Source := FX + UInt64(FirstRow) * Cardinal(FWidth) * SizeOf(Single);
  FGPU.Launch(FNormKernel, Rows, 1, 1,
    [@Source, @Dest, @Params.Weight, @Params.Bias, @FWidth, @FEpsilon]);
end;

procedure TLayerNormModel.Project(const Params: TParams; Source, Dest: TDevicePtr;
  Rows, Inputs, Outputs: Integer; Activation: TActivation; Residual: Boolean);
begin
  var Kind := Integer(Activation);
  var AddResidual := Integer(Residual);
  FGPU.Launch(FLinearKernel, (Outputs + 3) div 4, Rows, 1,
    [@Source, @Params.Weight, @Params.Bias, @Dest, @Inputs, @Outputs, @Kind, @AddResidual]);
end;

procedure TLayerNormModel.Block(const Layer: TLayer; Rows: Integer);
var
  Source, NewKeys, NewValues: TDevicePtr;
begin
  Source := FX;
  if FPreNorm then
  begin
    Normalize(Layer.Norm1, FNorm, Rows);
    Source := FNorm;
  end;
  var Offset := UInt64(FPosition) * Cardinal(FWidth) * SizeOf(Single);
  NewKeys := Layer.Keys + Offset;
  NewValues := Layer.Values + Offset;
  Project(Layer.Q, Source, FQuery, Rows, FWidth, FWidth);
  Project(Layer.K, Source, NewKeys, Rows, FWidth, FWidth);
  Project(Layer.V, Source, NewValues, Rows, FWidth, FWidth);
  if FRope then
    FGPU.Launch(FRopeKernel, Rows, 1, 1,
      [@FQuery, @NewKeys, @FWidth, @FHeadDim, @FPosition, @FTheta]);
  FGPU.Launch(FAttentionKernel, FHeads, Rows, (FHeadDim + 127) div 128,
    [@FQuery, @Layer.Keys, @Layer.Values, @FAttention, @FWidth, @FHeadDim, @FPosition, @FCausal]);
  Project(Layer.O, FAttention, FX, Rows, FWidth, FWidth, daNone, True);
  if FPreNorm then
    Normalize(Layer.Norm2, FNorm, Rows)
  else
    Normalize(Layer.Norm1, FX, Rows);
  Project(Layer.W1, Source, FHidden, Rows, FWidth, FInner, FActivation);
  Project(Layer.W2, FHidden, FX, Rows, FInner, FWidth, daNone, True);
  if not FPreNorm then
    Normalize(Layer.Norm2, FX, Rows);
end;

procedure TInferenceModel.Reset;
begin
  // Only [0, Position) is visible. A new prompt overwrites stale rows.
  FPosition := 0;
end;

function TInferenceModel.SupportsCache: Boolean;
begin
  Result := FCausal <> 0;
end;

function TInferenceModel.IsStopToken(ID: Integer): Boolean;
begin
  if Length(FStopIDs) = 0 then Exit(ID = FEosID);
  for var Stop in FStopIDs do
    if ID = Stop then Exit(True);
  Result := False;
end;

function TLayerNormModel.Forward(const Tokens: array of Integer; LastOnly: Boolean): TArray<Single>;
begin
  if (Length(Tokens) = 0) or (Length(Tokens) > 65535) or
    (Length(Tokens) > FContext - FPosition) then
    raise EArgumentException.Create('Empty input or context limit exceeded');
  if not SupportsCache and (FPosition <> 0) then
    raise EArgumentException.Create('Noncausal attention requires a complete sequence after Reset');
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
    if FPositions <> 0 then
      FGPU.Launch(FEmbedKernel, Rows, 1, 1, [@FIds, @FEmbedding, @FX, @FWidth, @FPosition, @FPositions])
    else
      FGPU.Launch(FEmbedKernel, Rows, 1, 1, [@FIds, @FEmbedding, @FX, @FWidth, @FPosition, @FAbsolute]);
    for var Layer in FLayers do
      Block(Layer, Rows);
    Normalize(FFinalNorm, FNorm, LogitRows, Rows - LogitRows);
    Project(FHead, FNorm, FLogits, LogitRows, FWidth, FVocab);
    SetLength(Result, Int64(LogitRows) * FVocab);
    FGPU.Download(@Result[0], FLogits, Length(Result) * SizeOf(Single));
    Inc(FPosition, Rows);
  finally
    FGPU.Leave;
  end;
end;

end.
