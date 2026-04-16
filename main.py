import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    app = Path(__file__).parent / "app.py"
    if app.exists():
        print("启动系统...")
        subprocess.run([sys.executable, str(app)])
    else:
        print("找不到 app.py")
