Unicode true
RequestExecutionLevel user
SetCompressor /SOLID lzma
ManifestDPIAware true

!include "MUI2.nsh"
!include "FileFunc.nsh"
!include "Sections.nsh"
!include "x64.nsh"

!define PRODUCT_NAME "회의록 속기"
!define START_LINK "${PRODUCT_NAME}.lnk"
!define UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\VerbatimTranscript"
!define INSTALL_MARKER "VerbatimTranscript.install"
!define CPU_INSTALL_SIZE "450 MiB"
!define GPU_INSTALL_SIZE "3.2 GiB"
!define MODEL_INSTALL_SIZE "163 MiB"

Name "${PRODUCT_NAME}"
OutFile "${OUTPUT_EXE}"
InstallDir "$LOCALAPPDATA\Programs\VerbatimTranscript"
SpaceTexts none
ShowInstDetails show
ShowUninstDetails show

Var Stage
Var Backup
Var Failure
Var InstallMode

!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN
!define MUI_FINISHPAGE_RUN_FUNCTION LaunchApp
!define MUI_FINISHPAGE_RUN_TEXT "회의록 속기 실행"
!define MUI_WELCOMEPAGE_TEXT "설치 전에 예상 용량을 확인하세요.$\r$\n$\r$\n설치 파일: 약 47 MiB$\r$\n앱 설치 후 (CPU): 약 ${CPU_INSTALL_SIZE}$\r$\n앱 설치 후 (GPU): 약 ${GPU_INSTALL_SIZE}$\r$\n$\r$\n모델은 별도이며 설치 후 약 ${MODEL_INSTALL_SIZE}를 사용합니다. 앱에서 출처를 확인하고 승인하면 다운로드합니다.$\r$\n$\r$\n설치 중에는 임시 저장 공간이 더 필요할 수 있습니다."
!insertmacro MUI_PAGE_WELCOME
!define MUI_PAGE_HEADER_SUBTEXT "예상 앱 설치 용량 · CPU ${CPU_INSTALL_SIZE} / GPU ${GPU_INSTALL_SIZE}"
!define MUI_COMPONENTSPAGE_TEXT_TOP "GPU 가속을 선택하면 CUDA 실행 환경이 설치됩니다. 모델 용량은 별도입니다."
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "Korean"

Section "회의록 속기 및 실행 환경" MainFiles
    SectionIn RO
SectionEnd

Section /o "NVIDIA GPU 가속 (CUDA 12)" GpuFiles
SectionEnd

Section "-Install"
    SetShellVarContext current
    SetRegView 64
    StrCpy $Stage "$INSTDIR.install"
    StrCpy $Backup "$INSTDIR.backup"

    SetOutPath "$TEMP"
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
    SetOutPath "$Stage\scripts"
    File "${SOURCE_DIR}/scripts/__init__.py"
    File "${SOURCE_DIR}/scripts/download.py"
    File "${SOURCE_DIR}/scripts/install.py"
    File "${SOURCE_DIR}/scripts/launch.py"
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
    StrCpy $Failure "이전 버전을 교체할 수 없습니다. 실행 중인 회의록 속기를 닫고 다시 설치하세요."
    IfFileExists "$INSTDIR\${INSTALL_MARKER}" backup_current
    IfFileExists "$INSTDIR\*.*" failed move_stage
backup_current:
    IfFileExists "$INSTDIR\models\*.*" 0 +4
    ClearErrors
    CopyFiles /SILENT "$INSTDIR\models" "$Stage"
    IfErrors failed
    RMDir /r "$Backup"
    ClearErrors
    Rename "$INSTDIR" "$Backup"
    IfErrors failed
move_stage:
    ClearErrors
    Rename "$Stage" "$INSTDIR"
    IfErrors rollback

    SetOutPath "$INSTDIR"
    CreateShortcut "$SMPROGRAMS\${START_LINK}" "$INSTDIR\python\pythonw.exe" '-I -X utf8 "$INSTDIR\scripts\launch.py" --ui'
    WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayName" "${PRODUCT_NAME}"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
    WriteRegStr HKCU "${UNINSTALL_KEY}" "InstallLocation" "$INSTDIR"
    WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoModify" 1
    WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoRepair" 1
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
    MessageBox MB_OK|MB_ICONEXCLAMATION "회의록 속기 설치 프로그램이 이미 실행 중입니다." /SD IDOK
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
    nsExec::ExecToStack /TIMEOUT=5000 '"$1" -L'
    Pop $0
    Pop $2
    StrCmp $0 0 0 no_gpu
    StrCpy $2 $2 4
    StrCmp $2 "GPU " 0 no_gpu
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
    RMDir /r "$INSTDIR\models"
    Delete "$INSTDIR\README.md"
    Delete "$INSTDIR\requirements.txt"
    Delete "$INSTDIR\${INSTALL_MARKER}"
    Delete "$INSTDIR\Uninstall.exe"
    RMDir "$INSTDIR"
    DeleteRegKey HKCU "${UNINSTALL_KEY}"
SectionEnd
