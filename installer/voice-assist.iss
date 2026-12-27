; voice-assist installer
;   ISCC.exe installer\voice-assist.iss                 - всё
;   ISCC.exe /DVariant=ru installer\voice-assist.iss    - только русская речь
; Одна сборка (dist) на все варианты: установщик берёт из неё нужные модели.
; Внутри варианта модели - компоненты, лишнее можно снять при установке.

#define AppName "voice-assist"
; версия и стадия - те же, что в version.py (тест сверяет); Stage "" - обычный выпуск
#define AppVersion "1.1.0"
#define Stage "beta"
#define AppPublisher "leksa-aleph"
#define AppURL "https://github.com/leksa-aleph/voice-assist-public"
#define AppExe "voice-assist.exe"
#define SrcDir "..\dist\voice-assist"
#define M "\_internal\models"

#ifndef Variant
  #define Variant "full"
#endif
#if Variant == "full"
  #define WithEnglish
  #define WithGpu
  #define Suffix ""
#elif Variant == "ru"
  #define WithGpu
  #define Suffix "-ru"
#else
  #error Variant: full или ru
#endif
#if Stage != ""
  #define FullVersion AppVersion + "-" + Stage
  #define VerName AppVersion + " " + Stage
  #define StageNote "%n%nЭто бета-версия: основное работает, но возможны ошибки."
#else
  #define FullVersion AppVersion
  #define VerName AppVersion
  #define StageNote ""
#endif

[Setup]
AppId={{8F3C1A42-6D71-4B90-9E2A-7C51D8A4E103}
AppName={#AppName}
AppVersion={#FullVersion}
AppVerName={#AppName} {#VerName}
VersionInfoVersion={#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}/issues
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
OutputDir=.\output
OutputBaseFilename=voice-assist-{#FullVersion}{#Suffix}-setup
Compression=lzma2/fast
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
WizardStyle=modern
UninstallDisplayIcon={app}\{#AppExe}
SetupIconFile=icon.ico
MinVersion=10.0.22000

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[Types]
#ifdef WithEnglish
Name: "full"; Description: "С переводом английской речи"
Name: "compact"; Description: "Без перевода"
  #define AllTypes "full compact custom"
#else
Name: "full"; Description: "Субтитры без перевода"
  #define AllTypes "full custom"
#endif
Name: "custom"; Description: "Выбрать"; Flags: iscustom

[Components]
Name: "main"; Description: "Субтитры и запись звука"; Types: {#AllTypes}; Flags: fixed
#ifdef WithEnglish
Name: "english"; Description: "Перевод с английского на русский"; Types: full
#endif
#ifdef WithGpu
Name: "gpu"; Description: "Распознавание на видеокарте (DirectML)"; Types: {#AllTypes}
#endif

[Files]
Source: "{#SrcDir}\*"; Excludes: "\_internal\models\translate\*,\_internal\models\onnx\gigaam-v4\encoder.fp16.onnx"; DestDir: "{app}"; Components: main; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#SrcDir}{#M}\onnx\gigaam-v4\encoder.fp16.onnx"; DestDir: "{app}{#M}\onnx\gigaam-v4"; Components: gpu; Flags: ignoreversion
#ifdef WithEnglish
Source: "{#SrcDir}{#M}\translate\*"; DestDir: "{app}{#M}\translate"; Components: english; Flags: ignoreversion
#endif
Source: "..\README.md"; DestDir: "{app}"; DestName: "README.txt"; Flags: ignoreversion
Source: "..\LICENSE"; DestDir: "{app}"; DestName: "LICENSE.txt"; Flags: ignoreversion
Source: "..\docs\THIRD_PARTY_NOTICES.md"; DestDir: "{app}"; DestName: "THIRD_PARTY_NOTICES.txt"; Flags: ignoreversion
Source: "..\docs\licenses\*.txt"; DestDir: "{app}\_internal\licenses\models"; Flags: ignoreversion

[InstallDelete]
; Only remove obsolete application files from 1.0. Never remove user profiles.
Type: files; Name: "{app}{#M}\onnx\v3_e2e_rnnt_encoder.*"
Type: files; Name: "{app}{#M}\onnx\v3_e2e_rnnt_vocab.txt"
Type: files; Name: "{app}{#M}\onnx\rnnt_head.npz"
Type: filesandordirs; Name: "{app}{#M}\parakeet"
#ifdef WithEnglish
Type: filesandordirs; Name: "{app}{#M}\translate"; Components: not english
#else
Type: filesandordirs; Name: "{app}{#M}\translate"
#endif
Type: files; Name: "{app}{#M}\onnx\gigaam-v4\encoder.fp16.onnx"; Components: not gpu

[Icons]
Name: "{group}\Voice Assist"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\Voice Assist"; Filename: "{app}\{#AppExe}"

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\_internal\__pycache__"

[Messages]
russian.WelcomeLabel2=Программа покажет субтитры для микрофона, звука выбранного приложения и Discord.%n%nМодели уже внутри. Видеокарта не обязательна.{#StageNote}
