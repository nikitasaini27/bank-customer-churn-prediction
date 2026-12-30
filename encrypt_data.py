from pathlib import Path
import tomllib

from cryptography.fernet import Fernet

root = Path(__file__).parent
secrets = root / ".streamlit" / "secrets.toml"

conf = tomllib.loads(secrets.read_text()) if secrets.exists() else {}
key = conf.get("DATA_KEY")
if not key:
    key = Fernet.generate_key().decode()
    secrets.parent.mkdir(exist_ok=True)
    secrets.write_text(f'DATA_KEY = "{key}"\n')

csv = root / "data" / "raw" / "European_Bank.csv"
(root / "data.enc").write_bytes(Fernet(key).encrypt(csv.read_bytes()))
print("Done: data.enc and .streamlit/secrets.toml")