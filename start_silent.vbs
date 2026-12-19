Set fso = CreateObject("Scripting.FileSystemObject")
Set WshShell = CreateObject("WScript.Shell")

appDir = fso.GetParentFolderName(WScript.ScriptFullName)
WshShell.CurrentDirectory = appDir

venvPythonw = appDir & "\.venv\Scripts\pythonw.exe"
localAppData = WshShell.ExpandEnvironmentStrings("%LOCALAPPDATA%")
userPythonw = localAppData & "\Programs\Python\Python312\pythonw.exe"

If fso.FileExists(venvPythonw) Then
    pythonwExe = venvPythonw
ElseIf fso.FileExists(userPythonw) Then
    pythonwExe = userPythonw
Else
    pythonwExe = "pythonw"
End If

WshShell.Run """" & pythonwExe & """ -m localcoach", 0, False
