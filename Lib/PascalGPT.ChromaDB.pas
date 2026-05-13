{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	Google's ChromaDB for Embedding use with PascalGPT
	This lib was created based on API Version 2
	https://docs.trychroma.com/docs/overview/getting-started#1-install

	# PascalGPT.ChromaDB v0.12.0  API: 2025-12-09

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides basic matrix operations
	such as Create(rows, cols). Source:	https://github.com/mikerabat/mrmath/wiki
	===============================================================================
}
{$R-}
unit PascalGPT.ChromaDB;

interface

uses
	System.SysUtils,
	System.StrUtils,
	System.Classes,
	System.JSON,
	System.Net.URLClient,
	System.Generics.Collections,
	REST.Client,
	REST.Types,
	Net.HttpClient,
	Matrix,
	System.Threading,
	PascalGPT.FP16Matrix,
	PascalGPT.Types,
	PascalGPT.Helpers;

const
	API_VERSION = 'v2';

type
	TChromaMetric = (cmCosine, cmL2, cmInnerProduct);

	TChromaDocument = record
		ID: string;
		Embedding: TFP16Matrix;
		Metadata: TJSONObject;
		constructor Create(const AEmbedding: TFP16Matrix; const AMeta: TJSONObject; const AID: string = '');
	end;

	TChromaQueryResult = record
		IDs: TArray<string>;
		Distances: TArray<Double>;
		Metadatas: TArray<TJSONObject>;
		Count: Integer;

		// Ensures that all owned JSON objects are released and arrays are reset
		procedure Clear;
	end;

	TChromaClient = class(TComponent)
	private
		FBaseURL: string;
		FPort: Word;
		FRest: TRESTClient;
		FReq: TRESTRequest;
		FResp: TRESTResponse;
		FLock: TObject;

		function MetricToString(M: TChromaMetric): string;
		procedure CheckError(const AOperation: string);
		procedure PrepareRequest(const AResource: string; AMethod: TRESTRequestMethod);
		procedure ExecuteRequest;

	public
		constructor Create(AOwner: TComponent; const AHost: string = 'localhost'; APort: Word = 8000); reintroduce;
		destructor Destroy; override;

		// Creates a new collection on the Chroma server with the desired similarity metric.
		function CreateCollection(const Name: string; Metric: TChromaMetric = cmCosine): Boolean;
		function NewCollection(const Name: string; Metric: TChromaMetric): Boolean;
		function CollectionExists(const Name: string): Boolean;
		function DeleteCollection(const Name: string): Boolean;
		function ListCollections: TArray<string>;

		// Inserts a batch of documents into an existing collection.
		function Insert(const CollectionName: string;	const Docs: TArray<TChromaDocument>): Boolean;

		// Runs a similarity query against a collection using a single embedding vector.
		function Query(const Collection: string; const Vector: TFP16Matrix; k: Integer = 5): TChromaQueryResult;

		// === Async versions (using TTask) ===
		function ChromaUpsert(const CollectionName: string; const IDs: array of string; const Documents: array of string;
			 const Metadatas: array of TJSONObject; const Embeddings: TArray < TArray < Double >> = []): Boolean;
		// Fire-and-forget asynchronous insert. Errors are written to stdout.
		function InsertAsync(const Collection: string; const Docs: TArray<TChromaDocument>): ITask;

		// Asynchronous query. Result is delivered on the main thread via OnComplete.
		function QueryAsync(const Collection: string; const Vector: TFP16Matrix; k: Integer;
			 const OnComplete: TProc<TChromaQueryResult>): ITask;

		// Simple heartbeat check for a local Chroma server.
		class function IsChromaServerAlive(AHost: String; APort: Word): Boolean;

		// Returns a UUID string without surrounding braces.
		function GetUUIDString: string;

    // Given a Colletion name returns its UUID
		function GetCollectionID(const Name: string): string;

		property BaseURL: string read FBaseURL;
	end;

implementation

{ TChromaDocument }

constructor TChromaDocument.Create(const AEmbedding: TFP16Matrix; const AMeta: TJSONObject; const AID: string);
begin
	Embedding := AEmbedding;
	Metadata := AMeta;
	ID := AID;
end;

{ TChromaQueryResult }

procedure TChromaQueryResult.Clear;
var
	i: Integer;
begin
	// Free any JSON objects we might own
	for i := 0 to High(Metadatas) do
		Metadatas[i].Free;

	SetLength(IDs, 0);
	SetLength(Distances, 0);
	SetLength(Metadatas, 0);
	Count := 0;
end;

{ TChromaClient }

constructor TChromaClient.Create(AOwner: TComponent; const AHost: string; APort: Word);
var
	tenant: String;
begin
	inherited Create(AOwner);
	tenant := Format('%d/api/%s/tenants/default_tenant/databases/default_database', [APort, API_VERSION]);
	// Build base URL: http[s]://host:port/api/v2

	if AHost.Contains('http') then
		FBaseURL := Format('%s:%s', [AHost, tenant])
	else
		FBaseURL := Format('http://%s:%s', [AHost, tenant]);

	if FBaseURL.EndsWith('/') then
		FBaseURL := FBaseURL.Substring(0, FBaseURL.Length - 1);


	FPort := APort;

	FRest := TRESTClient.Create(nil);
	FResp := TRESTResponse.Create(nil);
	FReq := TRESTRequest.Create(nil);

	FReq.Client := FRest;
	FReq.Response := FResp;

	FRest.BaseURL := FBaseURL;
	FRest.Accept := 'application/json';
	FRest.ContentType := 'application/json';

	// Simple lock object to protect request/response from concurrent access
	FLock := TObject.Create;
end;

destructor TChromaClient.Destroy;
begin
	FReq.Free;
	FResp.Free;
	FRest.Free;
	FLock.Free;
	inherited;
end;

function TChromaClient.MetricToString(M: TChromaMetric): string;
begin
	case M of
		cmCosine:
			Result := 'cosine';
		cmL2:
			Result := 'l2';
		cmInnerProduct:
			Result := 'ip';
	else
		Result := 'cosine';
	end;
end;

procedure TChromaClient.CheckError(const AOperation: string);
begin
	// Centralized HTTP error handling for easier debugging/logging
	if FResp.StatusCode >= 400 then
		raise Exception.CreateFmt('ChromaDB %s failed (%d): %s', [AOperation, FResp.StatusCode, FResp.Content]);
end;

procedure TChromaClient.PrepareRequest(const AResource: string; AMethod: TRESTRequestMethod);
begin
	// Prepare the shared request object for a new HTTP call
	FReq.ResetToDefaults;
	FReq.Client := FRest;
	FReq.Response := FResp;
	FReq.Resource := AResource;
	FReq.Method := AMethod;
end;

procedure TChromaClient.ExecuteRequest;
begin
	// Protect the underlying REST client from concurrent access
	TMonitor.Enter(FLock);
	try
		FReq.Execute;
	finally
		TMonitor.Exit(FLock);
	end;
end;

function TChromaClient.ListCollections: TArray<string>;
var
	res: TJSONArray;
	i: Integer;
begin
	FReq.ResetToDefaults;
	FRest.BaseURL := FBaseURL + '/collections';
	FReq.Resource := '';
	FReq.Method := rmGET;
	FReq.Execute;

	CheckError('ListCollections');

	res := TJSONObject.ParseJSONValue(FResp.Content) as TJSONArray;
	try
		SetLength(Result, res.Count);
		for i := 0 to res.Count - 1 do
			Result[i] := res.Items[i].GetValue<string>('name');
	finally
		res.Free;
	end;
end;

function TChromaClient.DeleteCollection(const Name: string): Boolean;
begin
	FReq.ResetToDefaults;
	FRest.BaseURL := FBaseURL + '/collections/' + Name;
	FReq.Resource := '';
	FReq.Method := rmDELETE;
	FReq.Execute;

	CheckError('DeleteCollection');
	Result := FResp.StatusCode = 200;
end;

function TChromaClient.CollectionExists(const Name: string): Boolean;
begin
	Result := False;

	FReq.ResetToDefaults;
	FRest.BaseURL := FBaseURL + '/collections/' + Name;
	FReq.Resource := '';
	FReq.Method := rmGET;

	try
		FReq.Execute;
		Result := FResp.StatusCode = 200;
	except
		on E: Exception do
			// Silently handle 404, re-raise others
			if FResp.StatusCode = 404 then
				Result := False
			else
				raise;
	end;
end;

function TChromaClient.CreateCollection(const Name: string; Metric: TChromaMetric = cmCosine): Boolean;
begin

	try
		Result := NewCollection(Name, Metric);
	except
		on E: Exception do
			if FResp.StatusCode = 409 then
			begin
				Writeln(Format('Collection "%s" already exists, using existing.', [Name]));
				Result := True; // Not an error, collection exists
			end
			else
				raise; // Re-raise other errors
	end;
end;

function TChromaClient.NewCollection(const Name: string; Metric: TChromaMetric): Boolean;
var
	body, meta: TJSONObject;
begin
	body := TJSONObject.Create;
	try
		meta := TJSONObject.Create;
		meta.AddPair('hnsw:space', MetricToString(Metric)); // This is correct

		body.AddPair('name', Name);
		body.AddPair('metadata', meta);

		FReq.ResetToDefaults;
		FRest.BaseURL := FBaseURL;
		FReq.Client := FRest;
		FReq.Response := FResp;
		FReq.AcceptCharset := 'UTF-8';
		FReq.Resource := 'collections';
		FReq.Method := rmPOST;
		FReq.AddBody(body.ToJSON, ctAPPLICATION_JSON);
		FReq.Execute;
		CheckError('CreateCollection');
		Result := True;
	finally
		body.Free;
	end;
end;

function TChromaClient.Insert(const CollectionName: string; const Docs: TArray<TChromaDocument>): Boolean;
var
  CollectionID: string;
  IDs, Vecs, MetaArr: TJSONArray;
  Payload: TJSONObject;
  i, j, Dim: Integer;
  VecArr: TJSONArray;
begin
	Result := False;
  if Length(Docs) = 0 then Exit(True);

  CollectionID := GetCollectionID(CollectionName);

  // Create all objects BEFORE the try block
  IDs := TJSONArray.Create;
  Vecs := TJSONArray.Create;
  MetaArr := TJSONArray.Create;
  Payload := TJSONObject.Create;

  try
    Dim := Docs[0].Embedding.Width;

    for i := 0 to High(Docs) do
    begin
      IDs.Add(IfThen(Docs[i].ID = '', GetUUIDString, Docs[i].ID));

      VecArr := TJSONArray.Create;
      for j := 0 to Dim - 1 do
        VecArr.Add(Docs[i].Embedding[j, 0]);
      Vecs.Add(VecArr);

      MetaArr.Add(Docs[i].Metadata);
    end;

    // Add arrays to payload - Payload takes ownership
    Payload.AddPair('ids', IDs);
    Payload.AddPair('embeddings', Vecs);
    Payload.AddPair('metadatas', MetaArr);

    // Execute request
    FReq.ResetToDefaults;
    FReq.Client := FRest;
    FReq.Response := FResp;
    FRest.BaseURL := FBaseURL;
    FReq.Resource := Format('collections/%s/add', [CollectionID]);
    FReq.Method := rmPOST;
    FReq.AcceptCharset := 'UTF-8';
    FReq.AddBody(Payload.ToJSON, ctAPPLICATION_JSON);

    //Writeln('DEBUG: Insert URL: ' + FRest.BaseURL + '/' + FReq.Resource);
    FReq.Execute;
    CheckError('Insert');
    Result := True;

  finally
    // ONLY free Payload - it frees its children (IDs, Vecs, MetaArr) recursively
    Payload.Free;
  end;
end;

function TChromaClient.Query(const Collection: string; const Vector: TFP16Matrix; k: Integer): TChromaQueryResult;
var
	body, res: TJSONObject;
	QArr, Emb: TJSONArray;
	i: Integer;
	IdsOuter, DistOuter, MetaOuter: TJSONArray;
	IdsArr, DistArr, MetaArr: TJSONArray;
	DistVal: TJSONValue;
begin
	Result.Clear;

	body := TJSONObject.Create;
	try
		// Build query_embeddings: [[v0, v1, ...]]
		Emb := TJSONArray.Create;

		//
		if Vector.Height <> 1 then
			raise Exception.CreateFmt('Chroma Query expects Vector.Height = 1, got %d', [Vector.Height]);

		for i := 0 to Vector.Width - 1 do
			Emb.Add(Vector[i, 0]);

		QArr := TJSONArray.Create;
		QArr.Add(Emb);

		body.AddPair('query_embeddings', QArr);
		body.AddPair('n_results', k);

		PrepareRequest(Format('collections/%s/query', [Collection]), rmPOST);
		FReq.AddBody(body.ToJSON, ctAPPLICATION_JSON);

		ExecuteRequest;
		CheckError('Query');

		res := TJSONObject.ParseJSONValue(FResp.Content) as TJSONObject;
		if not Assigned(res) then
			Exit;

		try
			// Defensive parsing: Chroma returns arrays-of-arrays
			if not res.TryGetValue<TJSONArray>('ids', IdsOuter) then
				Exit;

			if (IdsOuter.Count = 0) or not(IdsOuter.Items[0] is TJSONArray) then
				Exit;

			IdsArr := IdsOuter.Items[0] as TJSONArray;

			if res.TryGetValue<TJSONArray>('distances', DistOuter) and (DistOuter.Count > 0) and
				 (DistOuter.Items[0] is TJSONArray) then
				DistArr := DistOuter.Items[0] as TJSONArray
			else
				DistArr := nil;

			if res.TryGetValue<TJSONArray>('metadatas', MetaOuter) and (MetaOuter.Count > 0) and
				 (MetaOuter.Items[0] is TJSONArray) then
				MetaArr := MetaOuter.Items[0] as TJSONArray
			else
				MetaArr := nil;

			Result.Count := IdsArr.Count;
			SetLength(Result.IDs, Result.Count);
			SetLength(Result.Distances, Result.Count);
			SetLength(Result.Metadatas, Result.Count);

			for i := 0 to Result.Count - 1 do
			begin
				Result.IDs[i] := IdsArr.Items[i].Value;

				if Assigned(DistArr) and (i < DistArr.Count) then
				begin
					DistVal := DistArr.Items[i];
					if DistVal is TJSONNumber then
						Result.Distances[i] := TJSONNumber(DistVal).AsDouble
					else
						Result.Distances[i] := 0.0;
				end
				else
					Result.Distances[i] := 0.0;

				// Deep copy metadata so that Res.Free does not invalidate our result
				if Assigned(MetaArr) and (i < MetaArr.Count) and (MetaArr.Items[i] is TJSONObject) then
					Result.Metadatas[i] := TJSONObject.ParseJSONValue(MetaArr.Items[i].ToJSON) as TJSONObject
				else
					Result.Metadatas[i] := nil;
			end;
		finally
			res.Free;
		end;
	finally
		body.Free;
	end;
end;

{ === ASYNC OPERATIONS ========================================================== }

function TChromaClient.InsertAsync(const Collection: string; const Docs: TArray<TChromaDocument>): ITask;
begin
	Result := TTask.Run(
		procedure
		begin
			try
				Insert(Collection, Docs);
			except
				on E: Exception do
					TThread.Queue(nil,
						procedure
						begin
							// For GUI apps you might want to route this to a logger instead of Writeln
							Writeln(Format('[Chroma Async Insert Error] %s', [E.Message]));
						end);
			end;
		end);
end;

function TChromaClient.QueryAsync(const Collection: string; const Vector: TFP16Matrix; k: Integer;
const OnComplete: TProc<TChromaQueryResult>): ITask;
begin
	Result := TTask.Run(
		procedure
		var
			R: TChromaQueryResult;
		begin
			try
				R := Query(Collection, Vector, k);
				if Assigned(OnComplete) then
					TThread.Queue(nil,
						procedure
						begin
							OnComplete(R);
						end);
			except
				on E: Exception do
					TThread.Queue(nil,
						procedure
						begin
							Writeln(Format('[Chroma Async Query Error] %s', [E.Message]));
						end);
			end;
		end);
end;

function TChromaClient.GetUUIDString: string;
var
	GUID: TGuid;
begin
	GUID := TGuid.NewGuid;
	Result := GUID.ToString;
	// Strip surrounding braces if present
	if Length(Result) = 38 then
		Result := Copy(Result, 2, 36)
	else
		Result := '';
end;

function TChromaClient.GetCollectionID(const Name: string): string;
var
  Collections: TJSONArray;
  i: Integer;
  CollObj: TJSONObject;
begin
  Result := '';

  FReq.ResetToDefaults;
  FReq.Client := FRest;
  FReq.Response := FResp;
  FRest.BaseURL := FBaseURL;
  FReq.Resource := 'collections';
  FReq.Method := rmGET;
  FReq.Execute;
  CheckError('GetCollectionID');

  Collections := TJSONObject.ParseJSONValue(FResp.Content) as TJSONArray;
  try
    for i := 0 to Collections.Count - 1 do
    begin
      CollObj := Collections.Items[i] as TJSONObject;
      if CollObj.GetValue<string>('name') = Name then
      begin
        Result := CollObj.GetValue<string>('id');
        Exit;
      end;
    end;
  finally
    Collections.Free;
  end;

  raise Exception.CreateFmt('Collection "%s" not found', [Name]);
end;

// This is a simple test for Chroma DB local server.
// For Cloud deployments you will typically use HTTPS and authentication.
class function TChromaClient.IsChromaServerAlive(AHost: String; APort: Word): Boolean;
var
	HTTP: THTTPClient;
	Response: IHTTPResponse;
	URL: string;
begin
	Result := False;
	HTTP := THTTPClient.Create;
	try
		HTTP.ConnectionTimeout := 4000;
		HTTP.ResponseTimeout := 4000;

		if AHost.Contains('http') then
			URL := Format('%s:%d/api/%s/heartbeat', [AHost, APort, API_VERSION])
		else
			URL := Format('http://%s:%d/api/%s/heartbeat', [AHost, APort, API_VERSION]);

		try
			Response := HTTP.Get(URL);
			Result := Response.StatusCode = 200;
		except
			on ENetHTTPClientException do
				Result := False;
			on Exception do
				Result := False;
		end;
	finally
		HTTP.Free;
	end;
end;

function TChromaClient.ChromaUpsert(const CollectionName: string; const IDs: array of string;
const Documents: array of string; const Metadatas: array of TJSONObject; // opcional
const Embeddings: TArray < TArray < Double >> = [] // opcional, array 2D de doubles
	 ): Boolean;
var
	HTTP: THTTPClient;
	Response: IHTTPResponse;
	URL: string;
	JSONBody, JSONIds, JSONDocs, JSONMetas, JSONEmbeds: TJSONObject;
	ArrIds, ArrDocs, ArrMetas, ArrEmbeddings, ArrVector: TJSONArray;
	i: Integer;
	Vector: TArray<Double>;
begin
	Result := False;

	HTTP := THTTPClient.Create;
	JSONBody := TJSONObject.Create;
	try
		HTTP.ContentType := 'application/json';
		HTTP.ConnectionTimeout := 10000;
		HTTP.ResponseTimeout := 30000;

		URL := FBaseURL + '/upsert';

		// ids
		ArrIds := TJSONArray.Create;
		for i := Low(IDs) to High(IDs) do
			ArrIds.Add(IDs[i]);
		JSONBody.AddPair('ids', ArrIds);

		// documents
		ArrDocs := TJSONArray.Create;
		for i := Low(Documents) to High(Documents) do
			ArrDocs.Add(Documents[i]);
		JSONBody.AddPair('documents', ArrDocs);

		// metadatas (opcional)
		if Length(Metadatas) > 0 then
		begin
			ArrMetas := TJSONArray.Create;
			for i := Low(Metadatas) to High(Metadatas) do
				ArrMetas.Add(Metadatas[i]); // já é TJSONObject
			JSONBody.AddPair('metadatas', ArrMetas);
		end;

		// embeddings (opcional)
		if Length(Embeddings) > 0 then
		begin
			ArrEmbeddings := TJSONArray.Create;
			for Vector in Embeddings do
			begin
				ArrVector := TJSONArray.Create;
				for var Value in Vector do
					ArrVector.Add(Value);
				ArrEmbeddings.Add(ArrVector);
			end;
			JSONBody.AddPair('embeddings', ArrEmbeddings);
		end;

		try
			Response := HTTP.Post(URL, TStringStream.Create(JSONBody.ToJSON, TEncoding.UTF8));
			Result := Response.StatusCode = 200;
		except
			on E: Exception do
				Result := False;
		end;

	finally
		JSONBody.Free;
		HTTP.Free;
	end;
end;

end.
