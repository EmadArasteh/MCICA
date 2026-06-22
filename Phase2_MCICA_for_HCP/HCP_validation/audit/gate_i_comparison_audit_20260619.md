# Gate I Comparison Harness Audit

Date: `2026-06-19`

Decision:

```text
Gate I: PASS — IMPLEMENTATION AND SYNTHETIC CONTAINER VALIDATION
First remaining failed gate: Gate J
Real-data smoke: NOT YET AUTHORIZED
```

## Installed-script evidence

```text
OneStepResampling.sh
5916767340958dead222101466a5207437ff08cddab3b3e318d5c9cf75590066

GenericfMRIVolumeProcessingPipeline.sh
1a4dc8c9928d5c04fe638cba0570d33ff7f66cacd124fd3e971d4f972cc08547

DistortionCorrectionAndEPIToT1wReg_FLIRTBBRAndFreeSurferBBRbased.sh
158067832a3014176fe20f81d1fcc1c939dd3b7aa7f61187a78beb7fa4a58e86
```

## Project artifact checksums

```text
gate_i_no_gdc_nonparity.yaml
9dc4e149b570e62ee645dd26b555d1c58c3960c07e9730daf4dae2b9137c2fc5

run_gate_i_one_step_container.sh
1b832a6a79cc26a81cc65b397ce64e92b9a2f315a666a278fbc6a31d7646bc3b

gate_i_comparison.py
94099da9c98e0114f00316e52259ae254da6c2294b5221c43a49dc42598a7278

test_gate_i_comparison.py
024e9ac38606391c93b53b7bb6f6272c7d1ed19232523b6a7d662cbe8e8a9453

gate_i_all_eight_dry_runs.json
7832f870f0cfc22ea9a9f64cfad1f889f491f3b7c33d0718a2591857e0ee14cd

gate_i_synthetic_smoke.json
a33b04fe280fd1a8a5b42874ca5cbd3641f26aac831ffe0c77fae9cfb222dd84

QuNex SIF
af05be53fd3d4e70c28a12b6fa6d8f5429a5b7ac2a34ac8e106d97dc497d1b34
```

## Boundary

The harness and its synthetic container validation are complete. The first
real H0/D0 smoke remains behind Gate J and explicit authorization.

