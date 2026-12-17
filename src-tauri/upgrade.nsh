; Give the tray app time to close its Python bridge and release the executable.
; This runs before Tauri's default passive-mode force-kill.
!macro NSIS_HOOK_PREINSTALL
  ${If} $UpdateMode = 1
  ${OrIf} ${Silent}
    StrCpy $R8 150
    sw_wait_for_exit:
    nsis_tauri_utils::FindProcessCurrentUser "${MAINBINARYNAME}.exe"
    Pop $R9
    ${If} $R9 = 0
      Sleep 100
      IntOp $R8 $R8 - 1
      IntCmp $R8 0 sw_still_running sw_still_running sw_wait_for_exit
      sw_still_running:
      MessageBox MB_ICONSTOP|MB_OK "Quit Silent Whisper from the system tray, then run setup again." /SD IDOK
      SetErrorLevel 1
      Abort
    ${EndIf}
  ${EndIf}
!macroend

; Don't restart an old executable if Windows skipped a locked file.
!macro NSIS_HOOK_POSTINSTALL
  ClearErrors
  GetDLLVersion "$INSTDIR\${MAINBINARYNAME}.exe" $R8 $R9
  IfErrors sw_incomplete
  IntOp $R7 $R8 >> 16
  IntOp $R8 $R8 & 0xFFFF
  IntOp $R9 $R9 >> 16
  StrCmp "$R7.$R8.$R9" "${VERSION}" 0 sw_incomplete
  IfFileExists "$INSTDIR\_up_\lipreader\bridge.py" 0 sw_incomplete
  IfFileExists "$INSTDIR\_up_\uv.lock" sw_upgrade_ok
  sw_incomplete:
  MessageBox MB_ICONSTOP|MB_OK "Setup could not verify Silent Whisper ${VERSION}. Close the app and run setup again." /SD IDOK
  SetErrorLevel 1
  Abort
  sw_upgrade_ok:
!macroend
