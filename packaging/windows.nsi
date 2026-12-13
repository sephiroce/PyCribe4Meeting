Unicode true
RequestExecutionLevel user
SetCompressor /SOLID lzma
ManifestDPIAware true

!include "MUI2.nsh"
!include "FileFunc.nsh"
!include "Sections.nsh"
!include "x64.nsh"
!include "nsDialogs.nsh"
!include "TextFunc.nsh"
!include "WordFunc.nsh"

!define PRODUCT_NAME "PyCribe4Meeting"
!define START_LINK "${PRODUCT_NAME}.lnk"
!define LEGACY_START_LINK "회의록 속기.lnk"
!define APP_ICON "pycribe4meeting.ico"
!define UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\VerbatimTranscript"
!define INSTALL_MARKER "VerbatimTranscript.install"
!define CPU_INSTALL_SIZE "480 MiB"
!define GPU_INSTALL_SIZE "3.2 GiB"
!define MODEL_INSTALL_SIZE "163 MiB"
!define SETUP_BG "101923"
!define SETUP_PANEL "182430"
!define SETUP_TEXT "EDF3FA"
!define SETUP_MUTED "A6B6C7"
!define SETUP_BLUE "8AC6FF"

Name "${PRODUCT_NAME}"
OutFile "${OUTPUT_EXE}"
VIProductVersion "${PRODUCT_VERSION}.0"
VIAddVersionKey /LANG=1042 "ProductName" "${PRODUCT_NAME}"
VIAddVersionKey /LANG=1042 "ProductVersion" "${PRODUCT_VERSION}"
VIAddVersionKey /LANG=1042 "FileVersion" "${PRODUCT_VERSION}"
VIAddVersionKey /LANG=1042 "FileDescription" "${PRODUCT_NAME} 설치 프로그램"
VIAddVersionKey /LANG=1042 "LegalCopyright" "Copyright (c) PyCribe4Meeting contributors"
InstallDir "$LOCALAPPDATA\Programs\VerbatimTranscript"
SpaceTexts none
SetFont "Malgun Gothic" 9
ShowInstDetails show
ShowUninstDetails show

Var Stage
Var Backup
Var Failure
Var InstallMode
Var SetupHeadingFont
Var RuntimeChoice
Var DriverVersion

!define MUI_ABORTWARNING
!define MUI_ICON "${SOURCE_DIR}/img/${APP_ICON}"
!define MUI_UNICON "${SOURCE_DIR}/img/${APP_ICON}"
!define MUI_BGCOLOR "${SETUP_PANEL}"
!define MUI_TEXTCOLOR "${SETUP_TEXT}"
!define MUI_CUSTOMFUNCTION_GUIINIT ThemeSetup
!define MUI_INSTFILESPAGE_COLORS "${SETUP_TEXT} ${SETUP_BG}"
Page custom SetupWelcome
Page custom SetupOptions SetupOptionsLeave
!define MUI_PAGE_CUSTOMFUNCTION_SHOW ThemeProgress
!insertmacro MUI_PAGE_INSTFILES
Page custom SetupFinish
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "Korean"

Section "${PRODUCT_NAME} 및 실행 환경" MainFiles
    SectionIn RO
SectionEnd

Section /o "NVIDIA GPU 가속 (CUDA 12)" GpuFiles
SectionEnd

!macro SetupLabel TOP HEIGHT TEXT COLOR
    ${NSD_CreateLabel} 7% ${TOP} 86% ${HEIGHT} "${TEXT}"
    Pop $0
    SetCtlColors $0 "${COLOR}" "${SETUP_BG}"
!macroend

Function ThemeSetup
    SetCtlColors $HWNDPARENT "${SETUP_TEXT}" "${SETUP_PANEL}"
    ShowWindow $mui.Branding.Background ${SW_HIDE}
    ShowWindow $mui.Branding.Text ${SW_HIDE}
    System::Call 'dwmapi::DwmSetWindowAttribute(p $HWNDPARENT, i 35, *i 0x302418, i 4)'
    System::Call 'dwmapi::DwmSetWindowAttribute(p $HWNDPARENT, i 36, *i 0xfaf3ed, i 4)'
    CreateFont $SetupHeadingFont "Malgun Gothic" 17 700
FunctionEnd

Function SetupWelcome
    !insertmacro MUI_HEADER_TEXT "${PRODUCT_NAME}" "Windows 11 설치"
    nsDialogs::Create 1018
    Pop $0
    StrCmp $0 error 0 +2
    Abort
    SetCtlColors $0 "${SETUP_TEXT}" "${SETUP_BG}"
    !insertmacro SetupLabel 10u 23u "${PRODUCT_NAME} 설치" "${SETUP_TEXT}"
    SendMessage $0 ${WM_SETFONT} $SetupHeadingFont 1
    !insertmacro SetupLabel 42u 17u "설치 파일 약 50 MiB" "${SETUP_BLUE}"
    !insertmacro SetupLabel 62u 20u "설치 후 CPU 약 ${CPU_INSTALL_SIZE}   /   GPU 약 ${GPU_INSTALL_SIZE}" "${SETUP_TEXT}"
    !insertmacro SetupLabel 88u 33u "음성 모델은 별도입니다. 앱에서 다운로드를 승인하면 설치 후 약 ${MODEL_INSTALL_SIZE}를 사용합니다." "${SETUP_MUTED}"
    !insertmacro SetupLabel 125u 20u "설치 중에는 임시 저장 공간이 더 필요할 수 있습니다." "${SETUP_MUTED}"
    nsDialogs::Show
FunctionEnd

Function SetupOptions
    !insertmacro MUI_HEADER_TEXT "실행 환경" "CPU 또는 NVIDIA GPU 가속을 선택하세요."
    nsDialogs::Create 1018
    Pop $0
    StrCmp $0 error 0 +2
    Abort
    SetCtlColors $0 "${SETUP_TEXT}" "${SETUP_BG}"
    !insertmacro SetupLabel 10u 23u "처리 장치 선택" "${SETUP_TEXT}"
    SendMessage $0 ${WM_SETFONT} $SetupHeadingFont 1
    ${NSD_CreateDropList} 7% 43u 86% 55u ""
    Pop $RuntimeChoice
    ${NSD_CB_AddString} $RuntimeChoice "CPU  ·  약 ${CPU_INSTALL_SIZE}"
    StrCmp $DriverVersion "" driver_choice_done
    ${NSD_CB_AddString} $RuntimeChoice "NVIDIA GPU 가속 (CUDA 12)  ·  약 ${GPU_INSTALL_SIZE}"
driver_choice_done:
    SetCtlColors $RuntimeChoice "${SETUP_TEXT}" "233241"
    SectionGetFlags ${GpuFiles} $0
    IntOp $0 $0 & ${SF_SELECTED}
    SendMessage $RuntimeChoice ${CB_SETCURSEL} $0 0
    StrCmp $DriverVersion "" show_cpu_setup
    !insertmacro SetupLabel 74u 33u "NVIDIA 드라이버 $DriverVersion 확인 · GPU 가속을 기본 선택했습니다." "${SETUP_BLUE}"
    Goto show_model_setup
show_cpu_setup:
    !insertmacro SetupLabel 74u 33u "CPU 실행 환경을 설치합니다. GPU를 쓰려면 CUDA 12를 지원하는 NVIDIA 드라이버가 필요합니다." "${SETUP_MUTED}"
show_model_setup:
    !insertmacro SetupLabel 112u 33u "설치가 끝난 뒤 모델 출처를 확인하고 다운로드를 승인할 수 있습니다." "${SETUP_MUTED}"
    nsDialogs::Show
FunctionEnd

Function SetupOptionsLeave
    SendMessage $RuntimeChoice ${CB_GETCURSEL} 0 0 $0
    StrCmp $0 1 use_gpu
    !insertmacro UnselectSection ${GpuFiles}
    Return
use_gpu:
    !insertmacro SelectSection ${GpuFiles}
FunctionEnd

Function ThemeProgress
    SetCtlColors $mui.InstFilesPage "${SETUP_TEXT}" "${SETUP_BG}"
    SetCtlColors $mui.InstFilesPage.Text "${SETUP_TEXT}" "${SETUP_BG}"
FunctionEnd

Function SetupFinish
    !insertmacro MUI_HEADER_TEXT "설치 완료" "${PRODUCT_NAME}을 시작할 수 있습니다."
    nsDialogs::Create 1018
    Pop $0
    StrCmp $0 error 0 +2
    Abort
    SetCtlColors $0 "${SETUP_TEXT}" "${SETUP_BG}"
    !insertmacro SetupLabel 10u 23u "설치가 완료되었습니다" "${SETUP_TEXT}"
    SendMessage $0 ${WM_SETFONT} $SetupHeadingFont 1
    !insertmacro SetupLabel 44u 30u "처음 실행할 때 모델 출처를 열어 다운로드 주소를 확인하세요." "${SETUP_MUTED}"
    ${NSD_CreateButton} 7% 83u 58% 22u "${PRODUCT_NAME} 실행"
    Pop $0
    ${NSD_OnClick} $0 StartInstalledApp
    nsDialogs::Show
FunctionEnd

Function StartInstalledApp
    Pop $0
    Call LaunchApp
    SendMessage $HWNDPARENT ${WM_COMMAND} 1 0
FunctionEnd

Section "-Install"
    SetShellVarContext current
    SetRegView 64
    StrCpy $Stage "$INSTDIR.install"
    StrCpy $Backup "$INSTDIR.backup"

    SetOutPath "$TEMP"
    StrCpy $Failure "이전 설치를 복구할 수 없습니다. 실행 중인 ${PRODUCT_NAME}을 닫고 다시 설치하세요."
    IfFileExists "$Backup\${INSTALL_MARKER}" 0 prepare_stage
    IfFileExists "$INSTDIR\${INSTALL_MARKER}" cleanup_backup
    IfFileExists "$INSTDIR\*.*" failed
    ClearErrors
    Rename "$Backup" "$INSTDIR"
    IfErrors failed
    Goto prepare_stage
cleanup_backup:
    RMDir /r "$Backup"
    IfFileExists "$Backup\*.*" failed
prepare_stage:
    RMDir /r "$Stage"
    CreateDirectory "$Stage"
    InitPluginsDir

    StrCpy $Failure "Python 실행 환경을 풀 수 없습니다."
    SetOutPath "$PLUGINSDIR"
    File /oname=python.tar.gz "${PYTHON_ARCHIVE}"
    StrCpy $1 "$WINDIR\Sysnative\tar.exe"
    IfFileExists "$1" +2
    StrCpy $1 "$SYSDIR\tar.exe"
    nsExec::ExecToLog '"$1" -xf "$PLUGINSDIR\python.tar.gz" -C "$Stage"'
    Pop $0
    StrCmp $0 0 0 failed

    StrCpy $Failure "앱 파일을 설치할 수 없습니다."
    ClearErrors
    SetOutPath "$Stage"
    File "${SOURCE_DIR}/requirements.txt"
    File "${SOURCE_DIR}/README.md"
    SetOutPath "$Stage\app"
    File "${SOURCE_DIR}/app/*.py"
    SetOutPath "$Stage\configs"
    File "${SOURCE_DIR}/configs/default.json"
    SetOutPath "$Stage\img"
    File "${SOURCE_DIR}/img/${APP_ICON}"
    File "${SOURCE_DIR}/img/pycribe4meeting-icon.png"
    File "${SOURCE_DIR}/img/pycribe4meeting-logo.png"
    File "${SOURCE_DIR}/img/screenshot.png"
    SetOutPath "$Stage\scripts"
    File "${SOURCE_DIR}/scripts/__init__.py"
    File "${SOURCE_DIR}/scripts/download.py"
    File "${SOURCE_DIR}/scripts/install.py"
    File "${SOURCE_DIR}/scripts/launch.py"
    SetOutPath "$Stage\tools\kenlm"
    File "${KENLM_DIST}/*"
    IfErrors failed

    StrCpy $Failure "실행 환경 설치에 실패했습니다. 인터넷 연결과 설치 상세 로그를 확인하세요."
    StrCpy $InstallMode "--cpu-only"
    SectionGetFlags ${GpuFiles} $0
    IntOp $0 $0 & ${SF_SELECTED}
    StrCmp $0 0 +2
    StrCpy $InstallMode ""
    SetOutPath "$Stage"
    nsExec::ExecToLog '"$Stage\python\python.exe" -I -X utf8 "$Stage\scripts\install.py" $InstallMode'
    Pop $0
    StrCmp $0 0 0 failed
    ClearErrors
    WriteUninstaller "$Stage\Uninstall.exe"
    IfErrors failed
    FileOpen $0 "$Stage\${INSTALL_MARKER}" w
    IfErrors failed
    FileWrite $0 "${PRODUCT_NAME}$\r$\n"
    FileClose $0
    IfErrors failed

    SetOutPath "$TEMP"
    StrCpy $Failure "이전 버전을 교체할 수 없습니다. 실행 중인 ${PRODUCT_NAME}을 닫고 다시 설치하세요."
    IfFileExists "$INSTDIR\${INSTALL_MARKER}" backup_current
    IfFileExists "$INSTDIR\*.*" failed move_stage
backup_current:
    IfFileExists "$INSTDIR\models\*.*" 0 +4
    ClearErrors
    CopyFiles /SILENT "$INSTDIR\models" "$Stage"
    IfErrors failed
    IfFileExists "$Backup\*.*" failed
    ClearErrors
    Rename "$INSTDIR" "$Backup"
    IfErrors failed
move_stage:
    ClearErrors
    Rename "$Stage" "$INSTDIR"
    IfErrors rollback

    SetOutPath "$INSTDIR"
    ClearErrors
    CreateShortcut "$SMPROGRAMS\${START_LINK}" "$INSTDIR\python\pythonw.exe" "-I -X utf8 scripts\launch.py --ui" "$INSTDIR\img\${APP_ICON}"
    IfErrors shortcut_done
    IfFileExists "$Backup\${INSTALL_MARKER}" 0 shortcut_done
    Delete "$SMPROGRAMS\${LEGACY_START_LINK}"
shortcut_done:
    WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayName" "${PRODUCT_NAME}"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayVersion" "${PRODUCT_VERSION}"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayIcon" "$INSTDIR\img\${APP_ICON}"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
    WriteRegStr HKCU "${UNINSTALL_KEY}" "InstallLocation" "$INSTDIR"
    WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoModify" 1
    WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoRepair" 1
    IfFileExists "$Backup\${INSTALL_MARKER}" 0 done
    RMDir /r "$Backup"
    Goto done

rollback:
    ClearErrors
    Rename "$Backup" "$INSTDIR"
failed:
    SetOutPath "$TEMP"
    RMDir /r "$Stage"
    SetErrorLevel 1
    MessageBox MB_OK|MB_ICONSTOP "$Failure" /SD IDOK
    Abort
done:
SectionEnd

Function .onInit
    ${IfNot} ${RunningX64}
        MessageBox MB_OK|MB_ICONSTOP "Windows 11 x64에서 설치할 수 있습니다." /SD IDOK
        Abort
    ${EndIf}
    System::Call 'kernel32::CreateMutexW(p 0, i 0, w "Local\VerbatimTranscriptSetup") p .r1 ?e'
    Pop $0
    StrCmp $0 183 0 +3
    MessageBox MB_OK|MB_ICONEXCLAMATION "${PRODUCT_NAME} 설치 프로그램이 이미 실행 중입니다." /SD IDOK
    Abort

    ${GetParameters} $0
    ClearErrors
    ${GetOptions} $0 "/CPU" $1
    IfErrors detect_gpu no_gpu
detect_gpu:
    SearchPath $1 "nvidia-smi.exe"
    StrCmp $1 "" 0 check_gpu
    StrCpy $1 "$WINDIR\Sysnative\nvidia-smi.exe"
    IfFileExists "$1" 0 no_gpu
check_gpu:
    nsExec::ExecToStack /TIMEOUT=5000 '"$1" --query-gpu=driver_version --format=csv,noheader'
    Pop $0
    Pop $2
    StrCmp $0 0 0 no_gpu
    ${TrimNewLines} "$2" $2
    ${WordFind} "$2" "$\r$\n" "+1" $2
    StrCmp $2 "" no_gpu
    ${VersionCompare} "$2" "528.33" $0
    StrCmp $0 2 no_gpu
    StrCpy $DriverVersion $2
    !insertmacro SelectSection ${GpuFiles}
no_gpu:
FunctionEnd

Function LaunchApp
    SetOutPath "$INSTDIR"
    Exec '"$INSTDIR\python\pythonw.exe" -I -X utf8 "$INSTDIR\scripts\launch.py" --ui'
FunctionEnd

Section "Uninstall"
    SetShellVarContext current
    SetRegView 64
    SetOutPath "$TEMP"
    Delete "$SMPROGRAMS\${START_LINK}"
    RMDir /r "$INSTDIR\python"
    RMDir /r "$INSTDIR\app"
    RMDir /r "$INSTDIR\configs"
    RMDir /r "$INSTDIR\scripts"
    RMDir /r "$INSTDIR\tools\kenlm"
    RMDir "$INSTDIR\tools"
    RMDir /r "$INSTDIR\models"
    Delete "$INSTDIR\img\${APP_ICON}"
    Delete "$INSTDIR\img\pycribe4meeting-icon.png"
    Delete "$INSTDIR\img\pycribe4meeting-logo.png"
    Delete "$INSTDIR\img\screenshot.png"
    RMDir "$INSTDIR\img"
    Delete "$INSTDIR\README.md"
    Delete "$INSTDIR\requirements.txt"
    Delete "$INSTDIR\${INSTALL_MARKER}"
    Delete "$INSTDIR\Uninstall.exe"
    RMDir "$INSTDIR"
    DeleteRegKey HKCU "${UNINSTALL_KEY}"
SectionEnd
