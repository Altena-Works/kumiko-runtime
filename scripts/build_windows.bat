@echo off
setlocal
set "ROOT=%~dp0.."
if not exist "%ROOT%\build" mkdir "%ROOT%\build"

if not defined CUDA_ARCH set "CUDA_ARCH=sm_120"
if not defined NVCC set "NVCC=nvcc"

echo [1/2] Building pclq_rt_cpu.dll (MSVC C++17 + OpenMP)...
cl /nologo /O2 /openmp /std:c++17 /LD /EHsc /Fe:"%ROOT%\build\pclq_rt_cpu.dll" "%ROOT%\csrc\pclq_rt_transcode_cpu.cpp"
if %errorlevel% neq 0 exit /b %errorlevel%

echo [2/2] Building pclq_sm120.dll (CUDA %CUDA_ARCH%)...
"%NVCC%" -O3 --use_fast_math --extended-lambda -std=c++17 -arch=%CUDA_ARCH% --shared --ptxas-options=-v -o "%ROOT%\build\pclq_sm120.dll" "%ROOT%\csrc\pclq_sm120.cu"
if %errorlevel% neq 0 exit /b %errorlevel%

echo [BUILD OK] Artifacts written to %ROOT%\build\
