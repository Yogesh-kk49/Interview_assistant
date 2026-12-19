Set fso = CreateObject("Scripting.FileSystemObject")
Set WshShell = CreateObject("WScript.Shell")

appDir = fso.GetParentFolderName(WScript.ScriptFullName)
WshShell.CurrentDirectory = appDir

localAppData = WshShell.ExpandEnvironmentStrings("%LOCALAPPDATA%")
pythonwExe = localAppData & "\Programs\Python\Python312\pythonw.exe"
If Not fso.FileExists(pythonwExe) Then
    pythonwExe = "pythonw"
End If

WshShell.Run """" & pythonwExe & """ -m localcoach", 0, False
