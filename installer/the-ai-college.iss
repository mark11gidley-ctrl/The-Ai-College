; The Ai College installer, compiled with Inno Setup 6 by scripts/build_installer.py, which passes
; /DAppVersion=... and /DStageDir=... (the folder it prepared: private Python, the app, launchers, docs).
;
; It installs for the current Windows user only, into %LOCALAPPDATA%\Programs\The Ai College, so it needs
; no administrator rights. Projects, runs and keys live in Documents\The Ai College and are never removed
; by the uninstaller. PyTorch and Ollama are optional downloads chosen on the "Select Additional Tasks" page.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef StageDir
  #define StageDir "..\build\installer\stage"
#endif
#define AppName "The Ai College"
#define DataDir "{userdocs}\The Ai College"

[Setup]
AppId={{6F1E2B7A-4C3D-4E8B-9A51-2D7C0E9B4F13}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=The Ai College
AppPublisherURL=https://github.com/mark11gidley-ctrl/The-Ai-College
AppSupportURL=https://github.com/mark11gidley-ctrl/The-Ai-College/issues
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
MinVersion=10.0
OutputBaseFilename=TheAiCollege-Setup-{#AppVersion}
SetupIconFile={#StageDir}\the-ai-college.ico
UninstallDisplayIcon={app}\the-ai-college.ico
UninstallDisplayName={#AppName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ChangesEnvironment=yes
SetupLogging=yes

[Tasks]
Name: "desktopicon"; Description: "Put a shortcut on the desktop"; GroupDescription: "Shortcuts:"
Name: "addtopath"; Description: "Let any command prompt run aistudio and ai-hub (adds them to your PATH)"; GroupDescription: "Shortcuts:"
Name: "pytorch"; Description: "PyTorch, for the bigger models and graphics card training (0.2 GB download, about 2.5 GB with an NVIDIA card)"; GroupDescription: "Optional downloads:"; Flags: unchecked
Name: "ollama"; Description: "Ollama, for chat specialists (about 1 GB; Ollama's own installer opens)"; GroupDescription: "Optional downloads:"; Check: not OllamaInstalled

[InstallDelete]
; An upgrade replaces the app's own code but keeps the private Python's other packages, PyTorch included.
Type: filesandordirs; Name: "{app}\python\Lib\site-packages\aistudio"
Type: filesandordirs; Name: "{app}\python\Lib\site-packages\aistudio-*.dist-info"

[Dirs]
Name: "{#DataDir}"; Flags: uninsneveruninstall

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\python\pythonw.exe"; Parameters: "-m aistudio.winapp --data ""{#DataDir}"""; WorkingDir: "{#DataDir}"; IconFilename: "{app}\the-ai-college.ico"; Comment: "Open The Ai College"
Name: "{group}\{#AppName} command prompt"; Filename: "{cmd}"; Parameters: "/k ""{app}\bin\aistudio-prompt.cmd"""; WorkingDir: "{#DataDir}"; IconFilename: "{app}\the-ai-college.ico"; Comment: "A command prompt where aistudio and ai-hub work"
Name: "{group}\Add PyTorch"; Filename: "{app}\bin\add-pytorch.cmd"; WorkingDir: "{#DataDir}"; Comment: "Download and install PyTorch for the bigger models"
Name: "{group}\Guides"; Filename: "{app}\docs"; Comment: "The Ai College guides"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\python\pythonw.exe"; Parameters: "-m aistudio.winapp --data ""{#DataDir}"""; WorkingDir: "{#DataDir}"; IconFilename: "{app}\the-ai-college.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\python\python.exe"; Parameters: "{code:TorchArgs}"; WorkingDir: "{#DataDir}"; StatusMsg: "Downloading and installing PyTorch. This can take several minutes..."; Tasks: pytorch; Flags: waituntilterminated
Filename: "{tmp}\OllamaSetup.exe"; StatusMsg: "Waiting for Ollama's installer to finish..."; Tasks: ollama; Check: OllamaDownloaded; Flags: waituntilterminated
Filename: "{app}\python\pythonw.exe"; Parameters: "-m aistudio.winapp --data ""{#DataDir}"""; WorkingDir: "{#DataDir}"; Description: "Open The Ai College now"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; PyTorch and other packages added after installing, and Python's caches, are not in Setup's file list.
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\docs"
Type: dirifempty; Name: "{app}"

[Code]
const
  EnvKey = 'Environment';
  OllamaUrl = 'https://ollama.com/download/OllamaSetup.exe';

var
  DownloadPage: TDownloadWizardPage;
  OllamaReady: Boolean;
  TasksDefaulted: Boolean;

function OllamaInstalled: Boolean;
begin
  Result := FileExists(ExpandConstant('{localappdata}\Programs\Ollama\ollama.exe')) or
            FileExists(ExpandConstant('{commonpf64}\Ollama\ollama.exe'));
end;

function HasNvidiaGpu: Boolean;
begin
  { The NVIDIA driver puts nvidia-smi.exe in System32. }
  Result := FileExists(ExpandConstant('{sys}\nvidia-smi.exe'));
end;

function OllamaDownloaded: Boolean;
begin
  Result := OllamaReady;
end;

function TorchArgs(Param: String): String;
begin
  Result := '-m aistudio setup torch --yes';
  if not WizardSilent then
    Result := Result + ' --pause-on-error';
end;

procedure InitializeWizard;
begin
  DownloadPage := CreateDownloadPage(SetupMessage(msgWizardPreparing), 'Downloading Ollama''s installer...', nil);
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  { With an NVIDIA card, PyTorch starts ticked; it can still be unticked. }
  if (CurPageID = wpSelectTasks) and not TasksDefaulted then
  begin
    TasksDefaulted := True;
    if HasNvidiaGpu then
      WizardSelectTasks('pytorch');
  end;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if (CurPageID = wpReady) and WizardIsTaskSelected('ollama') then
  begin
    DownloadPage.Clear;
    DownloadPage.Add(OllamaUrl, 'OllamaSetup.exe', '');
    DownloadPage.Show;
    try
      try
        DownloadPage.Download;
        OllamaReady := True;
      except
        if DownloadPage.AbortedByUser then
          Log('Ollama download cancelled')
        else
          SuppressibleMsgBox('Ollama could not be downloaded: ' + GetExceptionMessage + #13#10#13#10 +
            'The Ai College will still be installed. You can install Ollama later from ollama.com.',
            mbInformation, MB_OK, IDOK);
      end;
    finally
      DownloadPage.Hide;
    end;
  end;
end;

function BinDir: String;
begin
  Result := ExpandConstant('{app}\bin');
end;

procedure AddToPath;
var
  Paths: String;
begin
  if not RegQueryStringValue(HKCU, EnvKey, 'Path', Paths) then
    Paths := '';
  if Pos(';' + Uppercase(BinDir) + ';', ';' + Uppercase(Paths) + ';') > 0 then
    exit;
  if (Paths <> '') and (Copy(Paths, Length(Paths), 1) <> ';') then
    Paths := Paths + ';';
  RegWriteExpandStringValue(HKCU, EnvKey, 'Path', Paths + BinDir);
end;

procedure RemoveFromPath;
var
  Paths, Padded: String;
  P: Integer;
begin
  if not RegQueryStringValue(HKCU, EnvKey, 'Path', Paths) then
    exit;
  Padded := ';' + Paths + ';';
  P := Pos(';' + Uppercase(BinDir) + ';', Uppercase(Padded));
  if P = 0 then
    exit;
  Delete(Padded, P, Length(BinDir) + 1);
  RegWriteExpandStringValue(HKCU, EnvKey, 'Path', Copy(Padded, 2, Length(Padded) - 2));
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and WizardIsTaskSelected('addtopath') then
    AddToPath;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
    RemoveFromPath;
end;
