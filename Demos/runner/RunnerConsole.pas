unit RunnerConsole;

{ Use the Windows Unicode console API in a terminal and UTF-8 on pipes.
  Byte-level BPE may split one character across as many as four tokens. }

interface

uses
  Winapi.Windows, System.SysUtils, System.Classes;

type
  TTokenStream = record
  private
    FPending: TBytes;
    procedure Emit(Count: Integer);
  public
    procedure Append(const Bytes: TBytes);
    procedure Finish;
  end;

  TPromptReader = class
  private
    FInput: THandle;
    FTerminal: Boolean;
    FBuffer: array[0..4095] of Byte;
    FNext, FCount: DWORD;
    FFirstLine: Boolean;
    function ReadPipeLine(out Text: string): Boolean;
  public
    constructor Create;
    function ReadPrompt(out Text: string): Boolean;
  end;

procedure WriteMessage(const Text: string; ToError: Boolean = True);

implementation

function IsConsole(Handle: THandle): Boolean;
var
  Mode: DWORD;
begin
  Result := GetConsoleMode(Handle, Mode);
end;

procedure WriteMessage(const Text: string; ToError: Boolean);
var
  Handle: THandle;
  Written: DWORD;
begin
  if Text = '' then Exit;
  if ToError then
    Handle := GetStdHandle(STD_ERROR_HANDLE)
  else
    Handle := GetStdHandle(STD_OUTPUT_HANDLE);
  if IsConsole(Handle) then
  begin
    if not WriteConsoleW(Handle, PChar(Text), Length(Text), Written, nil) then
      RaiseLastOSError;
  end
  else
  begin
    var Bytes := TEncoding.UTF8.GetBytes(Text);
    var Offset := 0;
    while Offset < Length(Bytes) do
    begin
      if not WriteFile(Handle, Bytes[Offset], Length(Bytes) - Offset, Written, nil) then
        RaiseLastOSError;
      if Written = 0 then raise EWriteError.Create('Short console write');
      Inc(Offset, Written);
    end;
  end;
end;

procedure TTokenStream.Emit(Count: Integer);
begin
  if Count = 0 then Exit;
  // Windows replaces malformed sequences, including a truncated final
  // character, with U+FFFD. Keep redirected output valid UTF-8 too.
  var Text: string;
  SetLength(Text, Count);
  var Size := MultiByteToWideChar(CP_UTF8, 0, PAnsiChar(FPending), Count, PChar(Text), Count);
  if Size = 0 then RaiseLastOSError;
  SetLength(Text, Size);
  WriteMessage(Text, False);
  FPending := Copy(FPending, Count, Length(FPending) - Count);
end;

procedure TTokenStream.Append(const Bytes: TBytes);
begin
  FPending := FPending + Bytes;
  var Start := High(FPending);
  while (Start >= 0) and ((FPending[Start] and $C0) = $80) do
    Dec(Start);
  if Start >= 0 then
  begin
    var Width := 1;
    case FPending[Start] of
      $C2..$DF: Width := 2;
      $E0..$EF: Width := 3;
      $F0..$F4: Width := 4;
    end;
    if Length(FPending) - Start < Width then
    begin
      Emit(Start);
      Exit;
    end;
  end;
  Emit(Length(FPending));
end;

procedure TTokenStream.Finish;
begin
  Emit(Length(FPending));
  WriteMessage(sLineBreak, False);
end;

constructor TPromptReader.Create;
begin
  inherited;
  FInput := GetStdHandle(STD_INPUT_HANDLE);
  FTerminal := IsConsole(FInput);
  FFirstLine := True;
end;

function TPromptReader.ReadPipeLine(out Text: string): Boolean;
begin
  // A pipe can stay open for many prompts. Return as soon as LF arrives,
  // and decode only after joining chunks that might split a UTF-8 sequence.
  var Line := TBytesStream.Create;
  try
    while True do
    begin
      if FNext = FCount then
      begin
        FNext := 0;
        if not ReadFile(FInput, FBuffer[0], SizeOf(FBuffer), FCount, nil) then
        begin
          if GetLastError <> ERROR_BROKEN_PIPE then RaiseLastOSError;
          FCount := 0;
        end;
        if FCount = 0 then
        begin
          if Line.Size = 0 then Exit(False);
          Break;
        end;
      end;
      var Start := FNext;
      while (FNext < FCount) and (FBuffer[FNext] <> 10) do Inc(FNext);
      if FNext > Start then Line.WriteBuffer(FBuffer[Start], FNext - Start);
      if FNext < FCount then
      begin
        Inc(FNext);
        Break;
      end;
    end;
    Text := TEncoding.UTF8.GetString(Line.Bytes, 0, Line.Size).TrimRight([#13]);
    if FFirstLine and Text.StartsWith(#$FEFF) then Delete(Text, 1, 1);
    FFirstLine := False;
    Result := True;
  finally
    Line.Free;
  end;
end;

function TPromptReader.ReadPrompt(out Text: string): Boolean;
var
  Buffer: array[0..1023] of Char;
  Count: DWORD;
begin
  if not FTerminal then Exit(ReadPipeLine(Text));
  WriteMessage('> ');
  Text := '';
  repeat
    if not ReadConsoleW(FInput, @Buffer[0], Length(Buffer), Count, nil) then
      RaiseLastOSError;
    if (Count = 0) or (Buffer[0] = #26) then Exit(False);
    Text := Text + string.Create(Buffer, 0, Count);
  until Text.EndsWith(#10);
  Text := Text.TrimRight([#13, #10]);
  Result := True;
end;

end.
