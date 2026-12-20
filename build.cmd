@echo off
setlocal
rem Run in a Visual Studio x64 Native Tools shell with Microsoft MPI.
if defined MPIROOT (
  set "MSMPI_INC=%MPIROOT%\include"
  set "MSMPI_LIB64=%MPIROOT%\lib"
)
if not defined MSMPI_INC (
  echo Set MPIROOT to the directory containing include and lib, or install MS-MPI SDK.
  exit /b 1
)
set "FLAGS=/nologo /std:c++17 /O2 /EHsc /MD /W3 /D_CRT_SECURE_NO_WARNINGS"
cl %FLAGS% /Ivendor /c src\io.cpp || exit /b 1
cl %FLAGS% src\seq.cpp io.obj /Fe:seq.exe || exit /b 1
cl %FLAGS% /openmp:llvm src\omp.cpp io.obj /Fe:omp.exe || exit /b 1
cl %FLAGS% /I"%MSMPI_INC%" src\mpi.cpp io.obj "%MSMPI_LIB64%\msmpi.lib" /Fe:mpi.exe || exit /b 1
