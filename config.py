# path
data = 'open-closed-kaggle'
seed = 42

# preprocessing
fs = 160
low = 8.0
high = 13.0
window_size = 20.0
batch_size = 32

# spiking neural network
epochs = 10
channel_names = ("O1", "OZ", "O2")
n_channels = len(channel_names)
n_neurons = 12
max_prob = 0.35
scale = 30.0
bands = ((1, 4), (4, 7), (7, 9), (9, 11), (11, 14), (14, 20), (20, 30), (30, 45), (45, 70), (1, 70))
