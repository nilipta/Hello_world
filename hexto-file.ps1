$hex = Get-Content -Path "hex.txt" -Raw
$bytes = [byte[]]($hex -split '([0-9a-fA-F]{2})' | Where-Object { $_ -ne '' } | ForEach-Object { [Convert]::ToByte($_, 16) })
[System.IO.File]::WriteAllBytes("output_file.ext", $bytes)