; Exercise the real upgrade hooks in a private directory without registering an app.
Unicode true
RequestExecutionLevel user
SilentInstall silent
SetCompressor /FINAL zlib
!include LogicLib.nsh
!include FileFunc.nsh
!addplugindir "${PLUGIN_DIR}"
!include "..\src-tauri\upgrade.nsh"
!define MAINBINARYNAME "sw-fixture"
OutFile "${OUT}\fixture-setup.exe"
Var UpdateMode

Section
  StrCpy $INSTDIR "$EXEDIR\Custom Folder"
  StrCpy $UpdateMode 0
  ${GetOptions} $CMDLINE "/UPDATE" $0
  ${IfNot} ${Errors}
    StrCpy $UpdateMode 1
  ${EndIf}
  SetOutPath "$INSTDIR"
  !insertmacro NSIS_HOOK_PREINSTALL
  ${GetOptions} $CMDLINE "/SKIPCOPY" $0
  ${If} ${Errors}
    File /oname=sw-fixture.exe "${APP}"
  ${EndIf}
  CreateDirectory "$INSTDIR\_up_\lipreader"
  File /oname=_up_\lipreader\bridge.py "..\lipreader\bridge.py"
  File /oname=_up_\uv.lock "..\uv.lock"
  !insertmacro NSIS_HOOK_POSTINSTALL
SectionEnd

Function .onInstSuccess
  ; Record success instead of opening a second copy of Silent Whisper.
  FileOpen $0 "$INSTDIR\success" w
  FileClose $0
FunctionEnd
