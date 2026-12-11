@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "PY="
set "PICK="
set "CHECK="
set "NO_BROWSER="
set "REQUEST="
set "RC=1"
:args
if "%~1"=="" goto discover
if /i "%~1"=="--check" (
  set "CHECK=1"
) else if /i "%~1"=="--select" (
  set "PICK=1"
) else if /i "%~1"=="--no-browser" (
  set "NO_BROWSER=1"
) else (
  set "REQUEST=%~1"
)
shift
goto args

:discover
if defined PICK goto manual
if not defined REQUEST if defined DIP_PYTHON set "REQUEST=%DIP_PYTHON%"
if defined REQUEST goto specified
echo 正在查找可用的 Python 环境，优先检查 dip ...
if /i "%CONDA_DEFAULT_ENV%"=="dip" call :probe "%CONDA_PREFIX%\python.exe"
if exist "%USERPROFILE%\.conda\environments.txt" for /f "usebackq delims=" %%E in ("%USERPROFILE%\.conda\environments.txt") do if /i "%%~nxE"=="dip" if not defined PY call :probe "%%E\python.exe"
for %%B in ("%USERPROFILE%" "%LOCALAPPDATA%" "%ProgramData%" "%SystemDrive%\") do for %%D in (anaconda3 miniconda3 miniforge3 mambaforge) do if not defined PY call :probe "%%~B\%%D\envs\dip\python.exe"
if defined CONDA_EXE if not defined PY for %%E in ("%CONDA_EXE%") do call :probe "%%~dpE..\envs\dip\python.exe"
if not defined PY for /f "delims=" %%E in ('where conda.exe 2^>nul') do if not defined PY call :probe "%%~dpE..\envs\dip\python.exe"
if not defined PY call :probe ".venv\Scripts\python.exe"
if defined VIRTUAL_ENV if not defined PY call :probe "%VIRTUAL_ENV%\Scripts\python.exe"
if defined CONDA_PREFIX if not defined PY call :probe "%CONDA_PREFIX%\python.exe"
if not defined PY if exist "%USERPROFILE%\.conda\environments.txt" for /f "usebackq delims=" %%E in ("%USERPROFILE%\.conda\environments.txt") do if not defined PY if /i not "%%~nxE"=="dip" call :probe "%%E\python.exe"
if not defined PY for /f "delims=" %%E in ('where python.exe 2^>nul ^| findstr /i /v "WindowsApps"') do if not defined PY call :probe "%%E"
if not defined PY for /f "delims=" %%E in ('py -3 -c "import sys;print(sys.executable)" 2^>nul') do call :probe "%%E"
if defined PY goto ready
echo 没有找到能运行网站的环境。请检查是否已安装 requirements.txt 中的依赖。
if defined CHECK goto done
goto manual

:specified
set "REQUEST=%REQUEST:"=%"
if not defined REQUEST goto done
if /i "%REQUEST:~-10%"=="python.exe" (
  set "CANDIDATE=%REQUEST%"
  call :try_path
) else (
  set "CANDIDATE=%REQUEST%\python.exe"
  call :try_path
  set "CANDIDATE=%REQUEST%\Scripts\python.exe"
  call :try_path
)
if defined PY goto ready
if exist "%USERPROFILE%\.conda\environments.txt" for /f "usebackq delims=" %%E in ("%USERPROFILE%\.conda\environments.txt") do if /i "%%~nxE"=="%REQUEST%" if not defined PY call :probe "%%E\python.exe"
if defined PY goto ready
echo 指定的环境不可用。请检查路径和依赖，或更换环境。
if defined CHECK if not defined PICK goto done

:manual
echo 请输入 Conda 环境名、环境文件夹路径或 python.exe 完整路径。
echo 示例：dip 或 C:\Miniconda3\envs\dip\python.exe
set "REQUEST="
set /p "REQUEST=指定环境（直接回车退出）："
if not defined REQUEST goto done
goto specified

:ready
echo Python: "%PY%"
if defined CHECK (
  set "RC=0"
  goto done
)
if defined NO_BROWSER (
  "%PY%" -B launch_local.py --no-browser
) else (
  "%PY%" -B launch_local.py
)
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" if not defined NO_BROWSER pause
:done
popd
exit /b %RC%

:probe
set "CANDIDATE=%~1"
:try_path
if defined PY exit /b 0
if not exist "%CANDIDATE%" exit /b 1
for %%F in ("%CANDIDATE%") do set "CANDIDATE=%%~fF"
"%CANDIDATE%" -B -c "import server,launch_local; from pathlib import Path; assert Path('web/index.html').is_file()" >nul 2>&1
if not errorlevel 1 set "PY=%CANDIDATE%"
exit /b 0
