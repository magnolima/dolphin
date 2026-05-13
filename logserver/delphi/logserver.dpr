program logserver;

{$APPTYPE CONSOLE}

uses
  System.SysUtils,
  System.IOUtils,
	Horse,
	Horse.ServerStatic,
	Horse.CORS;

var
  ServeDir: string;
  Port: Integer;

begin
  try
    // Default port
    Port := 9000;
    
    // Get directory from command line
    if ParamCount < 1 then
    begin
      WriteLn('Usage: logserver.exe <directory_path> [port]');
      WriteLn('Example: logserver.exe "C:\logs" 9000');
      Exit;
    end;
    
    ServeDir := ParamStr(1);
    
    // Optional port parameter
    if ParamCount >= 2 then
      Port := StrToIntDef(ParamStr(2), 9000);
    
    // Validate directory exists
    if not TDirectory.Exists(ServeDir) then
    begin
      WriteLn('Error: Directory does not exist: ', ServeDir);
      Exit;
    end;
    
    WriteLn('========================================');
    WriteLn('PascalGPT Log Server');
    WriteLn('========================================');
		WriteLn('Serving directory: ', ServeDir);
    WriteLn('Port: ', Port);
    WriteLn('========================================');
    WriteLn('');
    WriteLn('Access logs at:');
    WriteLn('  http://localhost:', Port, '/processing.jsonl');
    WriteLn('');
    WriteLn('Press Ctrl+C to stop server');
    WriteLn('');
    
    // Configure CORS to allow browser access
    THorse.Use(CORS);
    
    // Serve static files from the directory
		THorse.Use(ServerStatic(ServeDir));

    // Start server
    THorse.Listen(Port);
    
  except
    on E: Exception do
		begin
      WriteLn('Fatal Error: ', E.Message);
      ExitCode := 1;
    end;
  end;
end.
