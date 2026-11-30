from pathlib import Path
import runpy

project_root = Path(__file__).resolve().parent
script_path = project_root / "documents" / "load_document.py"

if not script_path.exists():
    raise FileNotFoundError(
        f"Could not find the document loader script at: {script_path}\n"
        "Make sure the file exists in the 'documents' folder."
    )

runpy.run_path(str(script_path), run_name="__main__")
