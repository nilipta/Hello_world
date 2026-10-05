@echo off
setlocal enabledelayedexpansion
set subnet=10.227.1

for /L %%i in (1,1,254) do (
    ping -n 1 -w 100 %%subnet%%.%%i | find "Reply" >nul
    if !errorlevel! == 0 (
        echo Active IP: %%subnet%%.%%i
    )
)

arp -a
pause