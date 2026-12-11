# Spaital Spiking Convolution Neural Network

An experimental spiking neural network for classifying eyes-open and eyes-closed states from EEG. Spatial-Spiking-CNN combines Common Spatial Patterns (CSP), 128 Leaky Integrate-and-Fire (LIF) neurons, and a 1D CNN that classifies the resulting spike sequences.

The project explores how spiking neural networks process EEG signals and learn temporal patterns through unsupervised synaptic plasticity.

## Dataset

The project uses EEG recordings from the EEG Motor Movement/Imagery Dataset (PhysioNet).

- 109 subjects
- 64 EEG channels
- 160 Hz sampling frequency
- Two conditions: Eyes Open / Eyes Closed

## Results

| data | people | accuracy |
|---|---:|---:|
| val | 16  | 94,79% |
| test | 17 | 87,25% |
