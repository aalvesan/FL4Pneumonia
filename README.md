# FL4Pneumonia

This repo is a small exercise on FL for pneumonia detection on chest X-rays. 
Three simulated hospitals train one shared CNN with FedAvg, and the corresponding data stays local at each site.
The training images of [PneumoniaMNIST](https://medmnist.com/) are split across the sites with
deliberately different shares of pneumonia cases. 
The communication between server and clients is implemented through a MQTT broker
([Mosquitto](https://mosquitto.org/)).
A schematic of the project setup is found below.

![A server and three hospitals exchange model weights through an MQTT broker over mutual TLS. The X-rays stay at each hospital, which trains with differential privacy and sends back masked weights](figures/setup.png)


## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The dataset (about 4 MB) downloads automatically on the first run.

## Run

Every hospital trains alone first (for comparison), then all three train together with FedAvg.
`make_certs.py` creates the certificates in `certs/` and `docker compose up -d` starts the broker.

```bash
python make_certs.py
docker compose up -d
python mqtt.py compare
```

To start the programs by hand:

```bash
# separate terminals
python mqtt.py server --sites 0 1 2
python mqtt.py client --id 0
python mqtt.py client --id 1
python mqtt.py client --id 2
```

`--sites` lists the hospitals that take part.

The server waits up to 120 seconds for the hospitals to answer (`--timeout` changes this). A
hospital that does not answer in time is dropped, and the run continues with the others.

`--noise` on the server turns on differential privacy, and
`python mqtt.py compare --noise 0.5 1 2 4 8` adds one private run per noise level.
`python plot_results.py` then draws the figures below from `site_metrics.json`.

## Results

Each model is tested on every hospital's own test set (one run, seed 0).

| Test AUC | Hospital A | Hospital B | Hospital C |
| --- | --- | --- | --- |
| Local training | 0.933 | 0.942 | 0.927 |
| FedAvg, all hospitals | 0.945 | 0.940 | 0.918 |

FedAvg helps the hospital with the most pneumonia cases and costs the one with the fewest, whose
data looks least like the average.

![Validation loss per round for local and federated training](figures/loss.png)

![ROC curves for local and federated training](figures/roc.png)

![Test AUC against the privacy budget for each hospital](figures/privacy.png)


## Security and Privacy

- All messages are encrypted with mutual TLS.
 An access list lets each site only publish in its own topic, and
read only what the server sends.

- For privacy, DP-SGD (Opacus) is used. Each hospital tracks its own privacy budget ε (at δ = 10⁻⁵)
and reports it with every update. The test AUC stays within one percentage point of the run
without noise down to ε of about 5 to 7, and drops clearly below ε of about 2.

- For secure aggregation, ECDH-based additive masking is implemented.
If a hospital drops out, the round is repeated without it.


## Data credit

The images come from **PneumoniaMNIST**, part of the [MedMNIST](https://medmnist.com/) collection,
which in turn is built from the paediatric chest X-ray dataset of Kermany et al.

- Jiancheng Yang et al., "MedMNIST v2 – A large-scale lightweight benchmark for 2D and 3D
  biomedical image classification", *Scientific Data*, 2023.
  [doi:10.1038/s41597-022-01721-8](https://doi.org/10.1038/s41597-022-01721-8)
- Daniel S. Kermany et al., "Identifying Medical Diagnoses and Treatable Diseases by Image-Based
  Deep Learning", *Cell*, 2018.
  [doi:10.1016/j.cell.2018.02.010](https://doi.org/10.1016/j.cell.2018.02.010)
