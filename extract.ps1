$ErrorActionPreference = 'Stop'

# Extract IPYNB
if (Get-Command node -ErrorAction SilentlyContinue) {
    node -e "const fs=require('fs'); try { const doc=JSON.parse(fs.readFileSync('ML_taller.ipynb', 'utf8')); let out=''; for(let c of doc.cells) { out+='--- '+c.cell_type+' ---\n'+(Array.isArray(c.source)?c.source.join(''):c.source)+'\n\n'; } fs.writeFileSync('extracted_ipynb.txt', out); } catch (e) { console.error('Node error:', e); }"
} else {
    Write-Host "Node not found. Trying to parse with Word or fallback..."
    # If no node, we can just use PowerShell's ConvertFrom-Json and hope depth is enough or it's PS Core
    try {
        $json = Get-Content 'ML_taller.ipynb' -Raw | ConvertFrom-Json
        $out = @()
        foreach ($c in $json.cells) {
            $out += "--- $($c.cell_type) ---"
            if ($c.source -is [array]) { $out += $c.source -join '' } else { $out += $c.source }
            $out += ""
        }
        $out | Out-File 'extracted_ipynb.txt' -Encoding utf8
    } catch {
        Write-Host "ConvertFrom-Json failed: $_"
    }
}

# Extract PDF
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $pdfPath = (Resolve-Path 'ML_taller.pdf').Path
    $doc = $word.Documents.Open($pdfPath, $false, $true)
    $doc.Content.Text | Out-File "extracted_pdf.txt" -Encoding utf8
    $doc.Close()
    $word.Quit()
} catch {
    Write-Host "Word extraction failed: $_"
}
