@echo off
setlocal
set "ROOT=%~dp0.."
if not exist "%ROOT%\build" mkdir "%ROOT%\build"

:: Auto-locate MSVC vcvars64.bat if cl.exe is not already in PATH
where cl >nul 2>nul
if %errorlevel% neq 0 (
    for %%V in (18 2022 2019) do (
        for %%E in (Community Professional Enterprise BuildTools) do (
            if exist "C:\Program Files\Microsoft Visual Studio\%%V\%%E\VC\Auxiliary\Build\vcvars64.bat" (
                call "C:\Program Files\Microsoft Visual Studio\%%V\%%E\VC\Auxiliary\Build\vcvars64.bat" >nul
                goto :msvc_ready
            )
        )
    )
)
:msvc_ready

if not defined NVCC (
    if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\nvcc.exe" (
        set "NVCC=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\nvcc.exe"
    ) else (
        set "NVCC=nvcc"
    )
)

set "CUDA_VISIBLE_DEVICES=-1"

echo [1/2] Building pclq_rt_cpu.dll (MSVC C++17 + OpenMP)...
cl /nologo /O2 /openmp /std:c++17 /LD /EHsc /Fo:"%ROOT%\build\pclq_rt_transcode_cpu.obj" /Fe:"%ROOT%\build\pclq_rt_cpu.dll" "%ROOT%\csrc\pclq_rt_transcode_cpu.cpp"
if %errorlevel% neq 0 exit /b %errorlevel%

:: Default: portable multi-arch fatbin across Ampere (sm_80/86), Ada (sm_89), Hopper (sm_90a), Blackwell (sm_120a) + PTX forward-compat
:: Override with e.g. set KRT_GENCODE=-arch=sm_120a for fast single-arch dev builds
if not defined KRT_GENCODE (
    if defined CUDA_ARCH (
        set "KRT_GENCODE=-arch=%CUDA_ARCH%"
    ) else (
        set "KRT_GENCODE=-gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90a,code=sm_90a -gencode arch=compute_120a,code=sm_120a -gencode arch=compute_80,code=compute_80"
    )
)

echo [2/2] Building krt_cuda.dll (%KRT_GENCODE%)...
"%NVCC%" -O3 --use_fast_math --extended-lambda --threads 0 -std=c++17 %KRT_GENCODE% --shared --ptxas-options=-v -I"%ROOT%\csrc" -o "%ROOT%\build\krt_cuda.dll" "%ROOT%\csrc\krt_kernels.cu"
if %errorlevel% neq 0 exit /b %errorlevel%

if defined NOESIS_HALO_DIR (
    if exist "%NOESIS_HALO_DIR%\cpp\src\llama-noesis-halo.cpp" (
        echo [3/3] Building optional noesis_halo.dll v3 from %NOESIS_HALO_DIR%...
        cl /nologo /O2 /openmp /std:c++17 /LD /EHsc /DLLAMA_SHARED /DLLAMA_BUILD /I"%NOESIS_HALO_DIR%\cpp\include" /Fo:"%ROOT%\build\llama-noesis-halo.obj" /Fe:"%ROOT%\build\noesis_halo.dll" "%NOESIS_HALO_DIR%\cpp\src\llama-noesis-halo.cpp"
        if %errorlevel% neq 0 exit /b %errorlevel%
    ) else if exist "%NOESIS_HALO_DIR%\src\llama-noesis-halo.cpp" (
        echo [3/3] Building optional noesis_halo.dll from %NOESIS_HALO_DIR%...
        cl /nologo /O2 /openmp /std:c++17 /LD /EHsc /DLLAMA_SHARED /DLLAMA_BUILD /I"%NOESIS_HALO_DIR%\include" /Fo:"%ROOT%\build\llama-noesis-halo.obj" /Fe:"%ROOT%\build\noesis_halo.dll" "%NOESIS_HALO_DIR%\src\llama-noesis-halo.cpp"
        if %errorlevel% neq 0 exit /b %errorlevel%
    )
)

echo [BUILD OK] Kumiko Runtime (krt) v5 artifacts written to %ROOT%\build\
