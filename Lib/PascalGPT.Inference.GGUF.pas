unit PascalGPT.Inference.GGUF;

{ Qwen2 GGUF metadata adapter. No sidecar configuration or tokenizer files. }

interface

uses
  System.SysUtils, System.JSON, PascalGPT.Inference.Weights, PascalGPT.IO.GGUF;

type
  TQwenGGUF = class(TGGUFFile)
  private
    function Scalar(const Key: string; Kind: TGGUFKind): TGGUFField;
    function Number(const Key: string): Integer;
    function RealValue(const Key: string): Single;
  public
    function Text(const Key: string): string;
    function Config: TJSONObject;
    function ChatSystem: string;
    function Vocabulary: TJSONObject;
    class function WeightName(const Name: string): string; static;
  end;

implementation

uses
  System.Generics.Collections;

procedure Check(OK: Boolean; const Key: string);
begin
  if not OK then raise EWeightFormat.Create('Invalid or unsupported GGUF field: ' + Key);
end;

function TQwenGGUF.Scalar(const Key: string; Kind: TGGUFKind): TGGUFField;
begin
  Result := Field(Key);
  Check(Result.Kind = Kind, Key);
end;

function TQwenGGUF.Text(const Key: string): string;
begin
  Result := Scalar(Key, gvString).Strings[0];
end;

function TQwenGGUF.Number(const Key: string): Integer;
begin
  var N := PCardinal(Scalar(Key, gvUInt32).Numbers)^;
  Check(N <= Cardinal(MaxInt), Key);
  Result := N;
end;

function TQwenGGUF.RealValue(const Key: string): Single;
begin
  Result := PSingle(Scalar(Key, gvFloat32).Numbers)^;
end;

function TQwenGGUF.ChatSystem: string;
const
  // Only the Qwen2.5 text-only ChatML branch. Never execute embedded Jinja.
  Start = '<|im_start|>system\n';
  Finish = '<|im_end|>\n';
begin
  var Template := Text('tokenizer.chat_template');
  var Branch := Pos('if messages[0][''role''] == ''system''', Template);
  if Branch > 0 then Branch := Pos('if messages[0][''role''] == ''system''', Template, Branch + 1);
  Check((Branch > 0) and Template.Contains('<|im_start|>assistant\n') and
    Template.Contains('''<|im_start|>'' + message.role + ''\n'' + message.content + ''<|im_end|>'''),
    'unsupported chat template');
  var DefaultBranch := Pos('{%- else %}', Template, Branch);
  var First := Pos(Start, Template, DefaultBranch);
  var Last := Pos(Finish, Template, First);
  Check((DefaultBranch > 0) and (First > 0) and (Last > First + Length(Start)),
    'default system message');
  Result := Copy(Template, First + Length(Start), Last - First - Length(Start));
  Check(not Result.Contains('{{') and not Result.Contains('<|'), 'system content');
end;

function TQwenGGUF.Config: TJSONObject;
begin
  Check(Text('general.architecture') = 'qwen2', 'general.architecture');
  Result := TJSONObject.Create;
  try
    Result.AddPair('model_type', 'qwen2');
    Result.AddPair('hidden_size', Number('qwen2.embedding_length'));
    Result.AddPair('intermediate_size', Number('qwen2.feed_forward_length'));
    Result.AddPair('num_attention_heads', Number('qwen2.attention.head_count'));
    Result.AddPair('num_key_value_heads', Number('qwen2.attention.head_count_kv'));
    Result.AddPair('num_hidden_layers', Number('qwen2.block_count'));
    Result.AddPair('max_position_embeddings', Number('qwen2.context_length'));
    Result.AddPair('rope_theta', RealValue('qwen2.rope.freq_base'));
    Result.AddPair('rms_norm_eps', RealValue('qwen2.attention.layer_norm_rms_epsilon'));
    var Tokens := Field('tokenizer.ggml.tokens').Strings;
    var Bos := Number('tokenizer.ggml.bos_token_id');
    var Eos := Number('tokenizer.ggml.eos_token_id');
    Check((Bos < Length(Tokens)) and (Tokens[Bos] = '<|endoftext|>') and
      (Eos < Length(Tokens)) and (Tokens[Eos] = '<|im_end|>'), 'Qwen2 stop IDs');
    Result.AddPair('vocab_size', Length(Tokens));
    Result.AddPair('bos_token_id', Number('tokenizer.ggml.bos_token_id'));
    Result.AddPair('eos_token_id', Number('tokenizer.ggml.eos_token_id'));
    Result.AddPair('tie_word_embeddings', not Contains('output.weight'));
  except
    Result.Free;
    raise;
  end;
end;

function TQwenGGUF.Vocabulary: TJSONObject;
begin
  Check(Text('general.architecture') = 'qwen2', 'general.architecture');
  Check(Text('tokenizer.ggml.model') = 'gpt2', 'tokenizer.ggml.model');
  Check(Text('tokenizer.ggml.pre') = 'qwen2', 'tokenizer.ggml.pre');
  Check(Scalar('tokenizer.ggml.add_bos_token', gvBool).Numbers^ = 0, 'add_bos_token');
  var Tokens := Field('tokenizer.ggml.tokens');
  var Types := Field('tokenizer.ggml.token_type');
  var Rules := Field('tokenizer.ggml.merges');
  Check((Tokens.Kind = gvArray) and (Tokens.ElementKind = gvString) and
    (Types.Kind = gvArray) and (Types.ElementKind = gvInt32) and
    (Types.Count = Tokens.Count), 'token_type');
  Check((Rules.Kind = gvArray) and (Rules.ElementKind = gvString), 'merges');
  Result := TJSONObject.Create;
  try
    var Vocab := TJSONObject.Create;
    Result.AddPair('vocab', Vocab);
    var Added := TJSONArray.Create;
    Result.AddPair('added_tokens', Added);
    var Merges := TJSONArray.Create;
    Result.AddPair('merges', Merges);
    var Padding := False;
    for var I := 0 to High(Tokens.Strings) do
    begin
      var Kind := PInteger(Types.Numbers + NativeInt(I) * 4)^;
      if Kind = 5 then
      begin
        Padding := True;
        Continue;
      end;
      Check(not Padding, 'non-trailing unused tokens');
      case Kind of
        1: Vocab.AddPair(Tokens.Strings[I], I);
        3, 4: Added.AddElement(TJSONObject.Create.AddPair('content', Tokens.Strings[I]).AddPair('id', I));
      else
        raise EWeightFormat.CreateFmt('Unsupported GGUF token type %d', [Kind]);
      end;
    end;
    for var Rule in Rules.Strings do Merges.Add(Rule);
  except
    Result.Free;
    raise;
  end;
end;

class function TQwenGGUF.WeightName(const Name: string): string;
const
  HF: array[0..8] of string = ('input_layernorm', 'post_attention_layernorm',
    'self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
    'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj');
  GG: array[0..8] of string = ('attn_norm', 'ffn_norm', 'attn_q', 'attn_k',
    'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down');
begin
  if Name = 'model.embed_tokens.weight' then Exit('token_embd.weight');
  if Name = 'model.norm.weight' then Exit('output_norm.weight');
  if Name = 'lm_head.weight' then Exit('output.weight');
  if Name.StartsWith('model.layers.') then
  begin
    var Tail := Copy(Name, Length('model.layers.') + 1, MaxInt);
    var Dot := Pos('.', Tail);
    var Prefix := 'blk.' + Copy(Tail, 1, Dot);
    Tail := Copy(Tail, Dot + 1, MaxInt);
    for var I := Low(HF) to High(HF) do
      if Tail.StartsWith(HF[I] + '.') then
        Exit(Prefix + GG[I] + Copy(Tail, Length(HF[I]) + 1, MaxInt));
  end;
  raise EWeightFormat.Create('Unknown GGUF tensor mapping: ' + Name);
end;

end.
