unit PascalGPT.Inference.Model;

{ One Dolphin sequence per model. Forward appends a prompt or a chunk to
  the cache. Request LastOnly for generation or all rows for parity checks. }

interface

uses
  System.SysUtils, PascalGPT.Inference.CUDA, PascalGPT.IO.SafeTensors.Mapped;

type
  TDolphinActivation = (daNone, daGeluNew, daRelu, daSilu, daLeakyRelu, daElu, daSelu);

  TDolphinModel = class
  private type
    TParams = record
      Weight, Bias: TDevicePtr;
    end;
    TLayer = record
      Norm1, Norm2, Q, K, V, O, W1, W2: TParams;
      Keys, Values: TDevicePtr;
    end;
  private
    FGPU: TInferenceCUDA;
    FEmbedKernel, FNormKernel, FLinearKernel, FRopeKernel, FAttentionKernel: Pointer;
    FWidth, FInner, FHeads, FHeadDim, FLayerCount, FVocab, FContext, FPosition: Integer;
    FEpsilon, FTheta: Single;
    FAbsolute, FCausal: Integer;
    FPreNorm, FRope, FBias: Boolean;
    FActivation: TDolphinActivation;
    FEmbedding: TDevicePtr;
    FFinalNorm, FHead: TParams;
    FLayers: TArray<TLayer>;
    FScratch, FIds, FX, FNorm, FQuery, FAttention, FHidden, FLogits: TDevicePtr;
    FCapacityBytes: UInt64;
    procedure ReadConfig(const FileName: string);
    procedure Bind(Store: TMappedSafeTensors);
    procedure Reserve(Rows, LogitRows: Integer);
    procedure Normalize(const Params: TParams; Dest: TDevicePtr; Rows: Integer; FirstRow: Integer = 0);
    procedure Project(const Params: TParams; Source, Dest: TDevicePtr;
      Rows, Inputs, Outputs: Integer; Activation: TDolphinActivation = daNone;
      Residual: Boolean = False);
    procedure Block(const Layer: TLayer; Rows: Integer);
  public
    constructor Create(const ModelPath, PTXFile: string);
    destructor Destroy; override;
    procedure Reset;
    function Forward(const Tokens: array of Integer; LastOnly: Boolean = False): TArray<Single>;
    property Position: Integer read FPosition;
    function SupportsCache: Boolean;
    property ContextLength: Integer read FContext;
    property VocabSize: Integer read FVocab;
  end;

implementation

uses
  System.IOUtils, System.JSON, System.Math, PascalGPT.Inference.Weights;

function ParseActivation(const Name: string): TDolphinActivation;
begin
  if Name = 'gelu_new' then Exit(daGeluNew);
  if Name = 'relu' then Exit(daRelu);
  if (Name = 'silu') or (Name = 'swish') then Exit(daSilu);
  if Name = 'leaky_relu' then Exit(daLeakyRelu);
  if Name = 'elu' then Exit(daElu);
  if Name = 'selu' then Exit(daSelu);
  raise EWeightFormat.Create('Unsupported Dolphin activation: ' + Name);
end;

procedure TDolphinModel.ReadConfig(const FileName: string);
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

begin
  var Root := TJSONObject.ParseJSONValue(TFile.ReadAllText(FileName));
  try
    if not (Root is TJSONObject) then
      raise EWeightFormat.Create('Invalid model configuration: ' + FileName);
    Config := TJSONObject(Root);
    if Config.GetValue<string>('model_type', '') <> 'pascalgpt' then
      raise EWeightFormat.Create('Expected a Dolphin (pascalgpt) export');
    FWidth := Dimension('n_embd');
    FInner := Dimension('n_inner');
    FHeads := Dimension('n_head');
    FLayerCount := Dimension('n_layer');
    FContext := Dimension('n_positions');
    FVocab := Dimension('vocab_size');
    if FWidth mod FHeads <> 0 then
      raise EWeightFormat.Create('n_embd must be divisible by n_head');
    FHeadDim := FWidth div FHeads;
    FActivation := ParseActivation(Config.GetValue<string>('activation_function', 'gelu_new'));
    FPreNorm := Config.GetValue<Boolean>('pascalgpt_use_prenorm', True);
    FCausal := Ord(Config.GetValue<Boolean>('pascalgpt_use_causal_mask', True));
    FBias := Config.GetValue<Boolean>('use_bias', True);
    FRope := Config.GetValue<Boolean>('pascalgpt_use_rope', False);
    FAbsolute := Ord(Config.GetValue<Boolean>('pascalgpt_use_absolute_pe', not FRope));
    FTheta := Config.GetValue<Double>('rope_theta', 10000.0);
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

constructor TDolphinModel.Create(const ModelPath, PTXFile: string);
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
  ReadConfig(TPath.Combine(ExtractFilePath(FileName), 'config.json'));
  var Store := TMappedSafeTensors.Create(FileName);
  try
    FGPU := TInferenceCUDA.Create(PTXFile);
    FGPU.Enter;
    try
      FEmbedKernel := FGPU.Kernel('embed');
      FNormKernel := FGPU.Kernel('layer_norm');
      FLinearKernel := FGPU.Kernel('linear');
      FRopeKernel := FGPU.Kernel('rope');
      FAttentionKernel := FGPU.Kernel('attention');
      Bind(Store);
    finally
      FGPU.Leave;
    end;
  finally
    Store.Free;
  end;
end;

destructor TDolphinModel.Destroy;
begin
  FGPU.Free;
  inherited;
end;

procedure TDolphinModel.Bind(Store: TMappedSafeTensors);
var
  Bound: Integer;

  function Upload(const Name: string; Rows: Integer; Cols: Integer = 0): TDevicePtr;
  begin
    var View := Store.Tensor(Name);
    if View.DType <> 'F32' then
      raise EWeightFormat.Create('Expected Dolphin F32 tensor: ' + Name);
    // SafeTensors matrices are [output rows, input columns]. The CUDA
    // projection reads contiguous rows, so no transpose is needed.
    if (Length(View.Shape) <> 1 + Ord(Cols <> 0)) or (View.Shape[0] <> Rows)
      or ((Cols <> 0) and (View.Shape[1] <> Cols)) then
      raise EWeightFormat.Create('SafeTensors shape mismatch: ' + Name);
    Result := FGPU.Allocate(View.ByteSize);
    FGPU.Upload(Result, View.Data, View.ByteSize);
    Inc(Bound);
  end;

  function Params(const Prefix: string; Rows: Integer; Cols: Integer = 0): TParams;
  begin
    Result.Weight := Upload(Prefix + '.weight', Rows, Cols);
    Result.Bias := 0;
    if (Cols = 0) or FBias then
      Result.Bias := Upload(Prefix + '.bias', Rows);
  end;

begin
  var Count := Length(Store.Names);
  if FLayerCount > Count div 10 then
    raise EWeightFormat.Create('Too few tensors for configured layer count');
  Bound := 0;
  FEmbedding := Upload('model.embed_tokens.weight', FVocab, FWidth);
  FFinalNorm := Params('model.final_layer_norm', FWidth);
  FHead := Params('model.lm_head', FVocab, FWidth);
  SetLength(FLayers, FLayerCount);
  var CacheBytes := Int64(FContext) * FWidth * SizeOf(Single);
  for var I := 0 to High(FLayers) do
  begin
    var Prefix := 'model.layers.' + IntToStr(I) + '.';
    var Attn := Prefix + 'self_attn.';
    var Layer: TLayer;
    Layer.Norm1 := Params(Prefix + 'input_layernorm', FWidth);
    Layer.Norm2 := Params(Prefix + 'post_attention_layernorm', FWidth);
    Layer.Q := Params(Attn + 'q_proj', FWidth, FWidth);
    Layer.K := Params(Attn + 'k_proj', FWidth, FWidth);
    Layer.V := Params(Attn + 'v_proj', FWidth, FWidth);
    Layer.O := Params(Attn + 'o_proj', FWidth, FWidth);
    Layer.W1 := Params(Prefix + 'mlp.w1', FInner, FWidth);
    Layer.W2 := Params(Prefix + 'mlp.w2', FWidth, FInner);
    Layer.Keys := FGPU.Allocate(CacheBytes);
    Layer.Values := FGPU.Allocate(CacheBytes);
    FLayers[I] := Layer;
  end;
  if Bound <> Count then
    raise EWeightFormat.Create('Unexpected extra tensors in Dolphin export');
end;

procedure TDolphinModel.Reserve(Rows, LogitRows: Integer);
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

procedure TDolphinModel.Normalize(const Params: TParams; Dest: TDevicePtr; Rows, FirstRow: Integer);
begin
  var Source := FX + UInt64(FirstRow) * Cardinal(FWidth) * SizeOf(Single);
  FGPU.Launch(FNormKernel, Rows, 1, 1,
    [@Source, @Dest, @Params.Weight, @Params.Bias, @FWidth, @FEpsilon]);
end;

procedure TDolphinModel.Project(const Params: TParams; Source, Dest: TDevicePtr;
  Rows, Inputs, Outputs: Integer; Activation: TDolphinActivation; Residual: Boolean);
begin
  var Kind := Integer(Activation);
  var AddResidual := Integer(Residual);
  FGPU.Launch(FLinearKernel, (Outputs + 3) div 4, Rows, 1,
    [@Source, @Params.Weight, @Params.Bias, @Dest, @Inputs, @Outputs, @Kind, @AddResidual]);
end;

procedure TDolphinModel.Block(const Layer: TLayer; Rows: Integer);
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

procedure TDolphinModel.Reset;
begin
  // Only [0, Position) is visible. A new prompt overwrites stale rows.
  FPosition := 0;
end;

function TDolphinModel.SupportsCache: Boolean;
begin
  Result := FCausal <> 0;
end;

function TDolphinModel.Forward(const Tokens: array of Integer; LastOnly: Boolean): TArray<Single>;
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
