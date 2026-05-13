unit DataModule;

interface

uses
	System.SysUtils, System.Classes, uMakerAi.Chat, uMakerAi.Chat.Ollama;

type
	TDM = class(TDataModule)
    LLMOptimizer: TAiOllamaChat;
		procedure DataModuleCreate(Sender: TObject);
		procedure DataModuleDestroy(Sender: TObject);
	private
		{ Private declarations }
	public
		{ Public declarations }
		function HandleLLMOptimize(const Prompt: string): string;
	end;

var
	DM: TDM;

implementation

{%CLASSGROUP 'System.Classes.TPersistent'}
{$R *.dfm}

procedure TDM.DataModuleCreate(Sender: TObject);
begin
	LLMOptimizer.keep_alive := '-1m';
	LLMOptimizer.AddMessageAndRun('', 'user', []);
end;

procedure TDM.DataModuleDestroy(Sender: TObject);
begin
	LLMOptimizer.keep_alive := '0';
	LLMOptimizer.AddMessageAndRun('', 'user', []);
end;

function TDM.HandleLLMOptimize(const Prompt: string): string;
begin
	Writeln('');
	Writeln('--- LLM Optimizer Prompt ---');
	Writeln(Prompt);
	Writeln('----------------------------');
	Writeln('');
	
	// Temporary implementation: just log it and return empty dummy valid JSON for later
	Result := '{"Placeholder":"dummy"}';
end;

end.
