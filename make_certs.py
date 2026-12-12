import subprocess
from pathlib import Path

from PneumoTest import N_SITES

DAYS = 365
KEY = "ec -pkeyopt ec_paramgen_curve:prime256v1"


def openssl(arguments: str) -> None:
    subprocess.run(["openssl", *arguments.split()], check=True)


Path("certs").mkdir(exist_ok=True)

openssl(
    f"req -x509 -newkey {KEY} -nodes -days {DAYS} -subj /CN=FL4Pneumonia-CA "
    "-keyout certs/ca.key -out certs/ca.crt"
)

Path("certs/broker.ext").write_text("subjectAltName=DNS:localhost,IP:127.0.0.1\n")

for name in ["broker", "server"] + [f"client-{i}" for i in range(N_SITES)]:
    common_name = "localhost" if name == "broker" else name
    extension = "-extfile certs/broker.ext" if name == "broker" else ""
    openssl(
        f"req -newkey {KEY} -nodes -subj /CN={common_name} "
        f"-keyout certs/{name}.key -out certs/{name}.csr"
    )
    openssl(
        f"x509 -req -days {DAYS} -in certs/{name}.csr -CA certs/ca.crt -CAkey certs/ca.key "
        f"-CAcreateserial -out certs/{name}.crt {extension}"
    )
