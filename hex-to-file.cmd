$hex = "YOUR_HEX_STRING_HERE"
$bytes = for ($i = 0; $i -lt $hex.Length; $i += 2) { [Convert]::ToByte($hex.Substring($i, 2), 16) }
[System.IO.File]::WriteAllBytes("output_file.ext", $bytes)