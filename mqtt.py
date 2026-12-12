import argparse
import copy
import io
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import paho.mqtt.client as mqtt
import torch
import torchvision.transforms as T
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import load_pem_private_key
from cryptography.x509 import load_pem_x509_certificate
from medmnist import PneumoniaMNIST
from opacus import PrivacyEngine
from torch.utils.data import DataLoader

from PneumoTest import (
    ALGORITHMS, BATCH_SIZE, DELTA, N_SITES, PATIENCE, SITES, PneumoCNN, aggregate,
    average_metrics, average_roc, client_update, evaluate, get_roc, mask, set_seed,
    split_data_per_site,
)

BROKER_HOST = "localhost"
BROKER_PORT = 8883
CERTS = Path(__file__).parent / "certs"

TOPIC_GLOBAL = "fl/global"
TOPIC_UPDATE = "fl/update/client-{client_id}"
TOPIC_UPDATE_ALL = "fl/update/+"
TOPIC_FINAL = "fl/final"
TOPIC_REPORT = "fl/report/client-{client_id}"
TOPIC_REPORT_ALL = "fl/report/+"
TOPIC_DONE = "fl/done"


def encode(message: dict) -> bytes:
    buffer = io.BytesIO()
    torch.save(message, buffer)
    return buffer.getvalue()


def decode(payload: bytes) -> dict:
    # refuse anything but tensors and plain containers
    return torch.load(io.BytesIO(payload), weights_only=True)


def connect(client_name: str) -> mqtt.Client:
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_name)
    client.tls_set(
        ca_certs=CERTS / "ca.crt",
        certfile=CERTS / f"{client_name}.crt",
        keyfile=CERTS / f"{client_name}.key",
    )
    try:
        client.connect(BROKER_HOST, BROKER_PORT)
    except OSError:
        sys.exit("Could not reach broker.")
    return client


class Server:
    def __init__(
        self,
        rounds: int,
        sites: list[int],
        algorithm: str,
        noise: float,
        timeout: float,
        model: torch.nn.Module,
    ) -> None:
        self.rounds = rounds
        self.sites = sites
        self.algorithm = algorithm
        self.noise = noise
        self.epsilon: dict[int, float | None] = {}
        self.timeout = timeout
        self.deadline = float("inf")
        self.round = 0
        self.global_model = model
        self.best_weights = copy.deepcopy(self.global_model.state_dict())
        self.best_round = 0
        self.best_loss = float("inf")
        self.history: list[float] = []
        self.final_sent = False
        self.updates: dict[int, dict] = {}
        self.reports: dict[int, dict] = {}

        self.mqtt = connect("server")
        self.mqtt.on_connect = self.on_connect
        self.mqtt.on_message = self.on_message

    def on_connect(self, client, userdata, flags, reason_code, properties) -> None:
        client.subscribe([(TOPIC_UPDATE_ALL, 1), (TOPIC_REPORT_ALL, 1)])
        self.broadcast()

    def broadcast(self) -> None:
        message = {
            "round": self.round,
            "weights": copy.deepcopy(self.global_model.state_dict()),
            "sites": self.sites,
            "train": self.round < self.rounds,
            "noise": self.noise,
        }
        self.mqtt.publish(TOPIC_GLOBAL, encode(message), qos=1, retain=True)
        self.deadline = time.monotonic() + self.timeout

    def on_message(self, client, userdata, msg: mqtt.MQTTMessage) -> None:
        message = decode(msg.payload)
        kind, sender = msg.topic.split("/")[1:]
        client_id = int(sender.removeprefix("client-"))

        if kind == "report":
            if client_id in self.sites:
                self.reports[client_id] = message
            if len(self.reports) == len(self.sites):
                self.finish()
            return

        if self.final_sent or message["round"] != self.round or client_id not in self.sites:
            print(f"  Hospital {SITES[client_id]}: update for round {message['round']} ignored")
            return

        self.updates[client_id] = message
        if len(self.updates) == len(self.sites):
            self.complete_round()

    def complete_round(self) -> None:
        updates = [self.updates[i] for i in self.sites]
        self.updates.clear()
        self.epsilon = {i: u["epsilon"] for i, u in zip(self.sites, updates)}
        metrics = average_metrics([u["validation"] for u in updates])
        self.history.append(metrics["Loss"])
        improved = metrics["Loss"] < self.best_loss
        if improved:
            self.best_loss = metrics["Loss"]
            self.best_weights = copy.deepcopy(self.global_model.state_dict())
            self.best_round = self.round
        print(
            f"  Round {self.round:2d} | validation loss {metrics['Loss']:.4f} "
            f"| validation accuracy {metrics['Accuracy']:.4f}"
            f"{' | best so far!' if improved else ''}"
        )

        stopped_early = self.round - self.best_round >= PATIENCE
        if stopped_early:
            print(f"  Stopped early: no lower validation loss for {PATIENCE} rounds")
        if stopped_early or self.round == self.rounds:
            self.mqtt.publish(TOPIC_GLOBAL, b"", qos=1, retain=True)
            final = {"sites": self.sites, "weights": self.best_weights}
            self.mqtt.publish(TOPIC_FINAL, encode(final), qos=1)
            self.final_sent = True
            self.deadline = time.monotonic() + self.timeout
            return

        self.global_model.load_state_dict(aggregate(
            [u["weights"] for u in updates], [u["n_samples"] for u in updates], self.algorithm
        ))
        self.round += 1
        self.broadcast()

    def on_timeout(self) -> None:
        self.deadline = float("inf")
        answers = self.reports if self.final_sent else self.updates
        missing = ", ".join(SITES[i] for i in self.sites if i not in answers)
        print(f"  No answer from hospital {missing} within {self.timeout:g} s", flush=True)
        self.sites = [i for i in self.sites if i in answers]
        if not self.sites:
            print("  No hospital answered: run stopped without results", flush=True)
            self.mqtt.publish(TOPIC_GLOBAL, b"", qos=1, retain=True)
            self.mqtt.publish(TOPIC_DONE, b"done", qos=1)
            self.mqtt.disconnect()
        elif self.final_sent:
            self.finish()
        else:
            self.updates.clear()
            self.broadcast()

    def finish(self) -> None:
        self.deadline = float("inf")
        per_site = {SITES[i]: self.reports[i]["test"] for i in self.sites}
        rocs = {SITES[i]: self.reports[i]["roc"] for i in self.sites}
        overall = average_metrics(list(per_site.values()))
        letters = [SITES[i] for i in self.sites]
        if len(letters) == 1:
            name = f"site_{letters[0]}"
        elif len(letters) == N_SITES:
            name = f"{self.algorithm}_allsites"
        else:
            name = f"{self.algorithm}_{len(letters)}sites_{''.join(letters)}"
        if self.noise:
            name += f"_noise{self.noise:g}"

        path = Path("site_metrics.json")
        results = json.loads(path.read_text()) if path.exists() else {}
        results[name] = {
            "validation_loss": self.history,
            "best_round": self.best_round,
            "test": overall,
            "test_per_site": per_site,
            "roc": rocs,
            "roc_all": average_roc(list(rocs.values()), list(per_site.values())),
            "noise": self.noise,
            "epsilon": {SITES[i]: self.epsilon[i] for i in self.sites},
        }
        path.write_text(json.dumps(results, indent=2))

        print(f"  {name}: check-up on each hospital's own test set (round {self.best_round})")
        for site, metrics in per_site.items():
            budget = ""
            if self.noise:
                budget = f" | privacy budget ε {self.epsilon[SITES.index(site)]:.2f}"
            print(
                f"  Hospital {site}: accuracy {metrics['Accuracy']:.4f} "
                f"| false positive rate {metrics['False_positive_rate']:.4f} "
                f"| false negative rate {metrics['False_negative_rate']:.4f} "
                f"| AUC {rocs[site]['AUC']:.4f}{budget}"
            )
        if len(self.sites) > 1:
            print(
                f"  All hospitals: accuracy {overall['Accuracy']:.4f} "
                f"| false positive rate {overall['False_positive_rate']:.4f} "
                f"| false negative rate {overall['False_negative_rate']:.4f}"
            )
        self.mqtt.publish(TOPIC_DONE, b"done", qos=1)
        self.mqtt.disconnect()

    def run(self) -> None:
        while self.mqtt.loop(timeout=1.0) == mqtt.MQTT_ERR_SUCCESS:
            if time.monotonic() > self.deadline:
                self.on_timeout()


class Client:
    def __init__(self, client_id: int, local_epochs: int, model: torch.nn.Module) -> None:
        self.client_id = client_id
        self.local_epochs = local_epochs

        image_to_tensor = T.Compose([T.ToTensor(), T.Normalize(mean=[0.5], std=[0.5])])
        data = {}
        for split in ("train", "val", "test"):
            full = PneumoniaMNIST(split=split, transform=image_to_tensor, download=True)
            data[split] = split_data_per_site(full)[client_id]
        self.n_samples = len(data["train"])
        labels = data["train"].dataset.labels.squeeze()[data["train"].indices]
        counts = np.bincount(labels, minlength=2)
        self.class_weights = torch.tensor(counts.min() / counts, dtype=torch.float32)
        print(
            f"  Hospital {SITES[client_id]}: {self.n_samples} training X-rays "
            f"| {counts[1]} w/ pneumonia ({counts[1] / self.n_samples:.1%}) | {counts[0]} normal",
            flush=True,
        )
        self.train_loader = DataLoader(data["train"], batch_size=BATCH_SIZE, shuffle=True)
        self.val_loader = DataLoader(data["val"], batch_size=256)
        self.test_loader = DataLoader(data["test"], batch_size=256)
        self.model = model
        self.privacy = PrivacyEngine()

        key = load_pem_private_key((CERTS / f"client-{client_id}.key").read_bytes(), None)
        authority = load_pem_x509_certificate((CERTS / "ca.crt").read_bytes())
        self.secrets = {}
        for other in range(N_SITES):
            if other != client_id:
                path = CERTS / f"client-{other}.crt"
                certificate = load_pem_x509_certificate(path.read_bytes())
                certificate.verify_directly_issued_by(authority)
                self.secrets[other] = key.exchange(ec.ECDH(), certificate.public_key())
        self.epsilon = None

        self.mqtt = connect(f"client-{client_id}")
        self.mqtt.on_connect = self.on_connect
        self.mqtt.on_message = self.on_message

    def on_connect(self, client, userdata, flags, reason_code, properties) -> None:
        client.subscribe([(TOPIC_GLOBAL, 1), (TOPIC_FINAL, 1), (TOPIC_DONE, 1)])

    def on_message(self, client, userdata, msg: mqtt.MQTTMessage) -> None:
        if msg.topic == TOPIC_DONE:
            client.disconnect()
            return
        if not msg.payload:
            return

        message = decode(msg.payload)
        if self.client_id not in message["sites"]:
            return
        self.model.load_state_dict(message["weights"])

        if msg.topic == TOPIC_FINAL:
            report = {
                "test": evaluate(self.model, self.test_loader),
                "roc": get_roc(self.model, self.test_loader),
            }
            topic = TOPIC_REPORT.format(client_id=self.client_id)
            client.publish(topic, encode(report), qos=1)
            return

        update = {
            "round": message["round"],
            "n_samples": self.n_samples,
            "validation": evaluate(self.model, self.val_loader),
        }
        if message["train"]:
            client_update(
                self.model, self.train_loader, self.local_epochs, self.class_weights,
                self.privacy, message["noise"],
            )
            secrets = {i: s for i, s in self.secrets.items() if i in message["sites"]}
            round_tag = f"{message['round']}/{message['sites']}"
            update["weights"] = mask(
                self.model.state_dict(), self.n_samples, secrets, self.client_id, round_tag
            )
            if message["noise"]:
                self.epsilon = float(self.privacy.get_epsilon(DELTA))
        update["epsilon"] = self.epsilon
        topic = TOPIC_UPDATE.format(client_id=self.client_id)
        client.publish(topic, encode(update), qos=1)

    def run(self) -> None:
        self.mqtt.loop_forever()


def main() -> None:
    parser = argparse.ArgumentParser()
    roles = parser.add_subparsers(dest="role", required=True)
    all_sites = list(range(N_SITES))

    server = roles.add_parser("server")
    server.add_argument("--rounds", type=int, default=50)
    server.add_argument("--sites", type=int, nargs="+", default=all_sites, choices=all_sites)
    server.add_argument("--algorithm", default=ALGORITHMS[0], choices=ALGORITHMS)
    server.add_argument("--noise", type=float, default=0.0)
    server.add_argument("--timeout", type=float, default=120)

    client = roles.add_parser("client")
    client.add_argument("--id", type=int, required=True, choices=all_sites)
    client.add_argument("--local-epochs", type=int, default=1)

    compare = roles.add_parser("compare")
    compare.add_argument("--rounds", type=int, default=50)
    compare.add_argument("--local-epochs", type=int, default=1)
    compare.add_argument("--noise", type=float, nargs="*", default=[])
    compare.add_argument("--timeout", type=float, default=120)

    args = parser.parse_args()
    set_seed()
    model = PneumoCNN()

    if args.role == "server":
        Server(
            args.rounds, sorted(set(args.sites)), args.algorithm, args.noise, args.timeout, model
        ).run()
    elif args.role == "client":
        Client(args.id, args.local_epochs, model).run()
    else:
        connect("server").disconnect()
        command = [sys.executable, __file__]
        runs = [([i], 0.0) for i in all_sites] + [(all_sites, n) for n in [0.0, *args.noise]]
        for sites, noise in runs:
            print(
                f"\nTraining hospitals: {', '.join(SITES[i] for i in sites)}"
                f"{f' (noise {noise:g})' if noise else ''}",
                flush=True,
            )
            server_args = ["server", "--rounds", str(args.rounds), "--sites", *map(str, sites)]
            server_args += ["--noise", str(noise), "--timeout", str(args.timeout)]
            processes = [subprocess.Popen(command + server_args)]
            for i in sites:
                client_args = ["client", "--id", str(i), "--local-epochs", str(args.local_epochs)]
                processes.append(subprocess.Popen(command + client_args))
            for process in processes:
                process.wait()


if __name__ == "__main__":
    main()
