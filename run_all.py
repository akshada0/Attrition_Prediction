"""Run the whole project: build + execute notebook, then build the reports."""
import subprocess, sys
subprocess.run([sys.executable, "src/generate_data.py"], check=True)   # skip this line if using your own data
subprocess.run([sys.executable, "src/build_notebook.py"], check=True)
subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute", "notebooks/attrition_models.ipynb",
                "--output", "attrition_models.ipynb", "--ExecutePreprocessor.timeout=1200"], check=True)
subprocess.run([sys.executable, "src/build_reports.py"], check=True)
