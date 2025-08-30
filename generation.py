import matplotlib.pyplot as plt
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from tqdm.notebook import tqdm
from einops import repeat, rearrange

from utils.geounet import *
# from utils.road_encoder import RoadEncoder
from utils.road_encoder import MAE_ViT
from utils.utils import *
from utils.config import args

temp = {}
for k, v in args.items():
    temp[k] = SimpleNamespace(**v)

config = SimpleNamespace(**temp)


# initialize the model with the configuration
unet = UNetModel(
    in_channels = config.model.in_channels,
    out_channels = config.model.out_channels,
    channels = config.model.channels,
    n_res_blocks = config.model.num_res_blocks,
    attention_levels = config.model.attention_levels,
    channel_multipliers = config.model.channel_multipliers,
    n_heads = config.model.n_heads,
    tf_layers = config.model.tf_layers,
    d_cond=128
).cuda()
# load the model
prePath = '/home/hjy/ControlTraj'
# prePath = 'D:/MyProjects/PythonAbout/DiffusionModel/DiffTraj'
unet.load_state_dict(
    torch.load(prePath+'/ControlTraj/txh_bs=256/05-16-16-28-48/models/unet_200.pt'))

# initialize the road encoder with RoadMAE
autoencoder = MAE_ViT(image_size=200,
                      patch_size=5,
                      emb_dim=128,
                      encoder_layer=8,
                      encoder_head=4,
                      decoder_layer=4,
                      decoder_head=4,
                      mask_ratio=0.00).cuda()
autoencoder.load_state_dict(torch.load(prePath+'/models/road_encoder_CD.pt'))

# autoencoder = RoadEncoder(
#     image_size=200,
#     output_seq_len=40,
#     emb_dim=128
# ).cuda()
# autoencoder.load_state_dict(torch.load('cnn_road_encoder_pretrained_txh.pt'))

# %%
n_steps = config.diffusion.num_diffusion_timesteps
beta = torch.linspace(config.diffusion.beta_start,
                      config.diffusion.beta_end, n_steps).cuda()
alpha = 1. - beta
alpha_bar = torch.cumprod(alpha, dim=0)
eta = 0.0
timesteps = 100
skip = n_steps // timesteps
seq = range(0, n_steps, skip)

# load head information for guide trajectory generation
head = np.load('./dataset/txh/part_head.npy',
               allow_pickle=True)
road = np.load('./dataset/txh/road.npy', allow_pickle=True)

head = torch.from_numpy(head).float()
road = torch.from_numpy(road).float()
dataset = TensorDataset(head, road)
dataloader = DataLoader(dataset,
                            batch_size=config.sampling.batch_size,
                            shuffle=True,
                            num_workers=0)

# the mean and std of head information, using for rescaling
# hmean = [0,131.8767232858963,279.6375770020534,7.6563997262149215,24.75904414901223,5.347314631104469]
# hstd = [1,248.83963991066219,329.48433108917385,11.528600647824929,28.26651684609567,16.88482730421734]

mean = np.array([114.39393006925329,30.462336662766425])
std = np.array([0.0024710087121766534,0.0007621821439581674])
# the original mean and std of trajectory length, using for rescaling the trajectory length
len_mean = 17.23174733388023  # Wuhan
len_std = 66.39688219363482  # Wuhan

Gen_traj = []
# Gen_head = []
for i in range(1):
    head,road = next(iter(dataloader))

    lengths = head[:, 3]
    lengths = lengths * len_std + len_mean
    lengths = lengths.int()
    tes = head[:,:6].numpy()
    # Gen_head.extend((tes*hstd+hmean))

    head = head.cuda()

    new_roads = []
    for i in range(len(road)):
        new_roads.append(resample_trajectory(road[i]))
    new_roads = np.array(new_roads)
    new_roads = new_roads.transpose(0, 2, 1)
    guide = torch.from_numpy(new_roads).float().cuda()
    with torch.no_grad():
        guide = autoencoder(guide)  # [batch_size, 40, 128]
        # guide, _ = autoencoder.encoder(guide)
        # guide = guide[1:, :, :]
        # guide = rearrange(guide, 't b c -> b t c')

    # Start with random noise
    x = torch.randn(config.sampling.batch_size, 2, config.data.traj_length).cuda()
    ims = []
    n = x.size(0)
    seq_next = [-1] + list(seq[:-1])
    for i, j in zip(reversed(seq), reversed(seq_next)):
        t = (torch.ones(n) * i).to(x.device)
        next_t = (torch.ones(n) * j).to(x.device)
        with torch.no_grad():
            pred_noise = unet(x, t, guide, head)
            # print(pred_noise.shape)
            x = p_xt(x, pred_noise, t, next_t, beta, eta)
            if i % 10 == 0:
                ims.append(x.cpu().squeeze(0))
    trajs = ims[-1].cpu().numpy()
    trajs = trajs[:,:2,:]
    # resample the trajectory length
    for j in range(config.sampling.batch_size):
        new_traj = resample_trajectory(trajs[j].T, lengths[j])
        new_traj = new_traj * std + mean
        Gen_traj.append(new_traj)
    break

plt.figure(figsize=(8, 8))
for i in range(len(Gen_traj)):
    traj = Gen_traj[i]
    plt.plot(traj[:, 0], traj[:, 1], color='blue', alpha=0.1)
plt.tight_layout()
plt.title('gen_txh_traj')
plt.grid(True)
plt.savefig('gen_txh_traj.png')
plt.show()

# Save Gen_traj to CSV
def save_trajectories_to_csv(trajectories, output_file='generated_trajectories.csv'):
    """
    Save generated trajectories to a CSV file in the format: id,lon,lat.

    Parameters:
    - trajectories: List of trajectories, each a NumPy array of shape (n_points, 2).
    - output_file: Path to save the CSV file.
    """
    data = []
    for traj_id, traj in enumerate(trajectories, 1):  # Start ID from 1
        for lon, lat in traj:
            data.append([traj_id, lon, lat])

    df = pd.DataFrame(data, columns=['id', 'lon', 'lat'])
    df.to_csv(output_file, index=False)
    print(f"Trajectories saved to {output_file}")


# Save the generated trajectories
save_trajectories_to_csv(Gen_traj)
