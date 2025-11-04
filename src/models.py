import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pickle
import dgl
from dgl.nn import GATConv
from torch.nn import TransformerEncoder
from torch.nn import TransformerDecoder
from src.dlutils import *
from src.constants import *
torch.manual_seed(1)

## Separate LSTM for each variable
class LSTM_Univariate(nn.Module):
	def __init__(self, feats):
		super(LSTM_Univariate, self).__init__()
		self.name = 'LSTM_Univariate'
		self.lr = 0.002
		self.n_feats = feats
		self.n_hidden = 1
		self.lstm = nn.ModuleList([nn.LSTM(1, self.n_hidden) for i in range(feats)])

	def forward(self, x):
		hidden = [(torch.rand(1, 1, self.n_hidden, dtype=torch.float64), 
			torch.randn(1, 1, self.n_hidden, dtype=torch.float64)) for i in range(self.n_feats)]
		outputs = []
		for i, g in enumerate(x):
			multivariate_output = []
			for j in range(self.n_feats):
				univariate_input = g.view(-1)[j].view(1, 1, -1)
				out, hidden[j] = self.lstm[j](univariate_input, hidden[j])
				multivariate_output.append(2 * out.view(-1))
			output = torch.cat(multivariate_output)
			outputs.append(output)
		return torch.stack(outputs)

## Simple Multi-Head Self-Attention Model
class Attention(nn.Module):
	def __init__(self, feats):
		super(Attention, self).__init__()
		self.name = 'Attention'
		self.lr = 0.0001
		self.n_feats = feats
		self.n_window = 5 # MHA w_size = 5
		self.n = self.n_feats * self.n_window
		self.atts = [ nn.Sequential( nn.Linear(self.n, feats * feats), 
				nn.ReLU(True))	for i in range(1)]
		self.atts = nn.ModuleList(self.atts)

	def forward(self, g):
		for at in self.atts:
			ats = at(g.view(-1)).reshape(self.n_feats, self.n_feats)
			g = torch.matmul(g, ats)		
		return g, ats

## LSTM_AD Model
class LSTM_AD(nn.Module):
	def __init__(self, feats):
		super(LSTM_AD, self).__init__()
		self.name = 'LSTM_AD'
		self.lr = 0.002
		self.n_feats = feats
		self.n_hidden = 64
		self.lstm = nn.LSTM(feats, self.n_hidden)
		self.lstm2 = nn.LSTM(feats, self.n_feats)
		self.fcn = nn.Sequential(nn.Linear(self.n_feats, self.n_feats), nn.Sigmoid())

	def forward(self, x):
		hidden = (torch.rand(1, 1, self.n_hidden, dtype=torch.float64), torch.randn(1, 1, self.n_hidden, dtype=torch.float64))
		hidden2 = (torch.rand(1, 1, self.n_feats, dtype=torch.float64), torch.randn(1, 1, self.n_feats, dtype=torch.float64))
		outputs = []
		for i, g in enumerate(x):
			out, hidden = self.lstm(g.view(1, 1, -1), hidden)
			out, hidden2 = self.lstm2(g.view(1, 1, -1), hidden2)
			out = self.fcn(out.view(-1))
			outputs.append(2 * out.view(-1))
		return torch.stack(outputs)

## DAGMM Model (ICLR 18)
class DAGMM(nn.Module):
	def __init__(self, feats):
		super(DAGMM, self).__init__()
		self.name = 'DAGMM'
		self.lr = 0.0001
		self.beta = 0.01
		self.n_feats = feats
		self.n_hidden = 16
		self.n_latent = 8
		self.n_window = 5 # DAGMM w_size = 5
		self.n = self.n_feats * self.n_window
		self.n_gmm = self.n_feats * self.n_window
		self.encoder = nn.Sequential(
			nn.Linear(self.n, self.n_hidden), nn.Tanh(),
			nn.Linear(self.n_hidden, self.n_hidden), nn.Tanh(),
			nn.Linear(self.n_hidden, self.n_latent)
		)
		self.decoder = nn.Sequential(
			nn.Linear(self.n_latent, self.n_hidden), nn.Tanh(),
			nn.Linear(self.n_hidden, self.n_hidden), nn.Tanh(),
			nn.Linear(self.n_hidden, self.n), nn.Sigmoid(),
		)
		self.estimate = nn.Sequential(
			nn.Linear(self.n_latent+2, self.n_hidden), nn.Tanh(), nn.Dropout(0.5),
			nn.Linear(self.n_hidden, self.n_gmm), nn.Softmax(dim=1),
		)

	def compute_reconstruction(self, x, x_hat):
		relative_euclidean_distance = (x-x_hat).norm(2, dim=1) / x.norm(2, dim=1)
		cosine_similarity = F.cosine_similarity(x, x_hat, dim=1)
		return relative_euclidean_distance, cosine_similarity

	def forward(self, x):
		## Encode Decoder
		x = x.view(1, -1)
		z_c = self.encoder(x)
		x_hat = self.decoder(z_c)
		## Compute Reconstructoin
		rec_1, rec_2 = self.compute_reconstruction(x, x_hat)
		z = torch.cat([z_c, rec_1.unsqueeze(-1), rec_2.unsqueeze(-1)], dim=1)
		## Estimate
		gamma = self.estimate(z)
		return z_c, x_hat.view(-1), z, gamma.view(-1)

## OmniAnomaly Model (KDD 19)
class OmniAnomaly(nn.Module):
	def __init__(self, feats):
		super(OmniAnomaly, self).__init__()
		self.name = 'OmniAnomaly'
		self.batch = 64 #随便设的
		self.n_window = 0 #随便设的
		self.lr = 0.002
		self.beta = 0.01
		self.n_feats = feats #已修改 原本是feats
		self.n_hidden = 32
		self.n_latent = 8
		self.lstm = nn.GRU(feats, self.n_hidden, 2)
		self.encoder = nn.Sequential(
			nn.Linear(self.n_hidden, self.n_hidden), nn.PReLU(),
			nn.Linear(self.n_hidden, self.n_hidden), nn.PReLU(),
			nn.Flatten(),
			nn.Linear(self.n_hidden, 2*self.n_latent)
		)
		self.decoder = nn.Sequential(
			nn.Linear(self.n_latent, self.n_hidden), nn.PReLU(),
			nn.Linear(self.n_hidden, self.n_hidden), nn.PReLU(),
			nn.Linear(self.n_hidden, self.n_feats), nn.Sigmoid(),
		)

	def forward(self, x, hidden=None):
		"""
		Args:
			x: Tensor of shape (seq_len, batch, n_feats)
			hidden: Optional initial hidden state (num_layers, batch, n_hidden)
		Returns:
			x_hat: (batch, n_feats), mu: (batch, n_latent), logvar: (batch, n_latent), hidden
		"""
		seq_len, batch = x.shape[0], x.shape[1]
		if hidden is None:
			hidden = torch.zeros(2, batch, self.n_hidden, dtype=x.dtype, device=x.device)
		else:
			# ensure dtype/device match
			hidden = hidden.to(dtype=x.dtype, device=x.device)
		# GRU expects (seq_len, batch, input_size)
		out, hidden = self.lstm(x, hidden)
		# take last time step: (batch, n_hidden)
		last = out[-1]
		# Encode
		enc = self.encoder(last)
		mu, logvar = torch.split(enc, [self.n_latent, self.n_latent], dim=-1)
		# Reparameterization trick
		std = torch.exp(0.5 * logvar)
		eps = torch.randn_like(std)
		z = mu + eps * std
		# Decode to reconstruction of the last element
		x_hat = self.decoder(z)
		return x_hat, mu, logvar, hidden



# class OmniAnomaly(nn.Module):
#     def __init__(self, feats):
#         super(OmniAnomaly, self).__init__()
#         self.name = 'OmniAnomaly'
#         self.batch = 64  # 随便设的
#         self.lr = 0.002
#         self.beta = 0.01
#         self.n_feats = feats
#         self.n_hidden = 32
#         self.n_latent = 8
#         self.lstm = nn.GRU(feats, self.n_hidden, 2)
#         self.encoder = nn.Sequential(
#             nn.Linear(self.n_hidden, self.n_hidden), nn.PReLU(),
#             nn.Linear(self.n_hidden, self.n_hidden), nn.PReLU(),
#             nn.Flatten(),
#             nn.Linear(self.n_hidden, 2 * self.n_latent)
#         )
#         self.decoder = nn.Sequential(
#             nn.Linear(self.n_latent, self.n_hidden), nn.PReLU(),
#             nn.Linear(self.n_hidden, self.n_hidden), nn.PReLU(),
#             nn.Linear(self.n_hidden, self.n_feats), nn.Sigmoid(),
#         )

#     def forward(self, x, hidden=None):
#         if hidden is None:
#             hidden = torch.rand(2, x.size(1), self.n_hidden, dtype=x.dtype, device=x.device)
#         out, hidden = self.lstm(x, hidden)
#         # 只取最后一个时间步的输出
#         x = self.encoder(out[-1])
#         mu, logvar = torch.split(x, [self.n_latent, self.n_latent], dim=-1)
#         # Reparameterization trick
#         std = torch.exp(0.5 * logvar)
#         eps = torch.randn_like(std)
#         x = mu + eps * std
#         # Decoder
#         x = self.decoder(x)
#         return x.view(-1), mu.view(-1), logvar.view(-1), hidden






## USAD Model (KDD 20)
class USAD(nn.Module):
	def __init__(self, feats):
		super(USAD, self).__init__()
		self.name = 'USAD'
		self.lr = 0.0001
		self.batch = 128
		self.n_feats = feats
		self.n_hidden = 16
		self.n_latent = 5
		self.n_window = 50 # USAD w_size = 5
		self.n = self.n_feats * self.n_window
		self.encoder = nn.Sequential(
			nn.Flatten(),
			nn.Linear(self.n, self.n_hidden), nn.ReLU(True),
			nn.Linear(self.n_hidden, self.n_hidden), nn.ReLU(True),
			nn.Linear(self.n_hidden, self.n_latent), nn.ReLU(True),
		)
		self.decoder1 = nn.Sequential(
			nn.Linear(self.n_latent,self.n_hidden), nn.ReLU(True),
			nn.Linear(self.n_hidden, self.n_hidden), nn.ReLU(True),
			nn.Linear(self.n_hidden, self.n), nn.Sigmoid(),
		)
		self.decoder2 = nn.Sequential(
			nn.Linear(self.n_latent,self.n_hidden), nn.ReLU(True),
			nn.Linear(self.n_hidden, self.n_hidden), nn.ReLU(True),
			nn.Linear(self.n_hidden, self.n), nn.Sigmoid(),
		)

	# def forward(self, g):
	# 	## Encode
	# 	print(self.n_feats)
	# 	print(g.shape)
	# 	print(g.view(self.batch,-1).shape)
	# 	z = self.encoder(g.view(self.batch,-1))
	# 	## Decoders (Phase 1)
	# 	ae1 = self.decoder1(z)
	# 	ae2 = self.decoder2(z)
	# 	## Encode-Decode (Phase 2)
	# 	ae2ae1 = self.decoder2(self.encoder(ae1))
	# 	return ae1.view(-1), ae2.view(-1), ae2ae1.view(-1)
	def forward(self, g):
		batch_size = g.size(0)
		n_window = g.size(1)
		n_feats = g.size(2)
		# 将输入数据展平为 (batch_size, n_window * n_feats)
		print(g.view(batch_size, -1))
		z = self.encoder(g.view(batch_size, -1))
		# Decoders (Phase 1)
		ae1 = self.decoder1(z).view(batch_size, n_window, n_feats)
		ae2 = self.decoder2(z).view(batch_size, n_window, n_feats)
		# Encode-Decode (Phase 2)
		ae2ae1 = self.decoder2(self.encoder(ae1.view(batch_size, -1))).view(batch_size, n_window, n_feats)
		return ae1, ae2, ae2ae1


## MSCRED Model (AAAI 19)
class MSCRED(nn.Module):
	def __init__(self, feats):
		super(MSCRED, self).__init__()
		self.name = 'MSCRED'
		self.lr = 0.0001
		self.n_feats = feats
		self.n_window = feats
		self.encoder = nn.ModuleList([
			ConvLSTM(1, 32, (3, 3), 1, True, True, False),
			ConvLSTM(32, 64, (3, 3), 1, True, True, False),
			ConvLSTM(64, 128, (3, 3), 1, True, True, False),
			]
		)
		self.decoder = nn.Sequential(
			nn.ConvTranspose2d(128, 64, (3, 3), 1, 1), nn.ReLU(True),
			nn.ConvTranspose2d(64, 32, (3, 3), 1, 1), nn.ReLU(True),
			nn.ConvTranspose2d(32, 1, (3, 3), 1, 1), nn.Sigmoid(),
		)

	def forward(self, g):
		## Encode
		z = g.view(1, 1, self.n_feats, self.n_window)
		for cell in self.encoder:
			_, z = cell(z.view(1, *z.shape))
			z = z[0][0]
		## Decode
		x = self.decoder(z)
		return x.view(-1)

## CAE-M Model (TKDE 21)
class CAE_M(nn.Module):
	def __init__(self, feats):
		super(CAE_M, self).__init__()
		self.name = 'CAE_M'
		self.lr = 0.001
		self.n_feats = feats
		self.n_window = feats
		self.encoder = nn.Sequential(
			nn.Conv2d(1, 8, (3, 3), 1, 1), nn.Sigmoid(),
			nn.Conv2d(8, 16, (3, 3), 1, 1), nn.Sigmoid(),
			nn.Conv2d(16, 32, (3, 3), 1, 1), nn.Sigmoid(),
		)
		self.decoder = nn.Sequential(
			nn.ConvTranspose2d(32, 4, (3, 3), 1, 1), nn.Sigmoid(),
			nn.ConvTranspose2d(4, 4, (3, 3), 1, 1), nn.Sigmoid(),
			nn.ConvTranspose2d(4, 1, (3, 3), 1, 1), nn.Sigmoid(),
		)

	def forward(self, g):
		## Encode
		z = g.view(1, 1, self.n_feats, self.n_window)
		z = self.encoder(z)
		## Decode
		x = self.decoder(z)
		return x.view(-1)

## MTAD_GAT Model (ICDM 20)
class MTAD_GAT(nn.Module):
	def __init__(self, feats):
		super(MTAD_GAT, self).__init__()
		self.name = 'MTAD_GAT'
		self.lr = 0.0001
		self.n_feats = feats
		self.n_window = feats
		self.n_hidden = feats * feats
		self.g = dgl.graph((torch.tensor(list(range(1, feats+1))), torch.tensor([0]*feats)))
		self.g = dgl.add_self_loop(self.g)
		self.feature_gat = GATConv(feats, 1, feats)
		self.time_gat = GATConv(feats, 1, feats)
		self.gru = nn.GRU((feats+1)*feats*3, feats*feats, 1)

	def forward(self, data, hidden):
		hidden = torch.rand(1, 1, self.n_hidden, dtype=torch.float64) if hidden is not None else hidden
		data = data.view(self.n_window, self.n_feats)
		data_r = torch.cat((torch.zeros(1, self.n_feats), data))
		feat_r = self.feature_gat(self.g, data_r)
		data_t = torch.cat((torch.zeros(1, self.n_feats), data.t()))
		time_r = self.time_gat(self.g, data_t)
		data = torch.cat((torch.zeros(1, self.n_feats), data))
		data = data.view(self.n_window+1, self.n_feats, 1)
		x = torch.cat((data, feat_r, time_r), dim=2).view(1, 1, -1)
		x, h = self.gru(x, hidden)
		return x.view(-1), h

## GDN Model (AAAI 21)
class GDN(nn.Module):
	def __init__(self, feats):
		super(GDN, self).__init__()
		self.name = 'GDN'
		self.lr = 0.0001
		self.n_feats = feats
		self.n_window = 5
		self.n_hidden = 16
		self.n = self.n_window * self.n_feats
		src_ids = np.repeat(np.array(list(range(feats))), feats)
		dst_ids = np.array(list(range(feats))*feats)
		self.g = dgl.graph((torch.tensor(src_ids), torch.tensor(dst_ids)))
		self.g = dgl.add_self_loop(self.g)
		self.feature_gat = GATConv(1, 1, feats)
		self.attention = nn.Sequential(
			nn.Linear(self.n, self.n_hidden), nn.LeakyReLU(True),
			nn.Linear(self.n_hidden, self.n_hidden), nn.LeakyReLU(True),
			nn.Linear(self.n_hidden, self.n_window), nn.Softmax(dim=0),
		)
		self.fcn = nn.Sequential(
			nn.Linear(self.n_feats, self.n_hidden), nn.LeakyReLU(True),
			nn.Linear(self.n_hidden, self.n_window), nn.Sigmoid(),
		)

	def forward(self, data):
		# Bahdanau style attention
		att_score = self.attention(data).view(self.n_window, 1)
		data = data.view(self.n_window, self.n_feats)
		data_r = torch.matmul(data.permute(1, 0), att_score)
		# GAT convolution on complete graph
		feat_r = self.feature_gat(self.g, data_r)
		feat_r = feat_r.view(self.n_feats, self.n_feats)
		# Pass through a FCN
		x = self.fcn(feat_r)
		return x.view(-1)

# MAD_GAN (ICANN 19)
class MAD_GAN(nn.Module):
	def __init__(self, feats):
		super(MAD_GAN, self).__init__()
		self.name = 'MAD_GAN'
		self.lr = 0.0001
		self.n_feats = feats
		self.n_hidden = 16
		self.n_window = 5 # MAD_GAN w_size = 5
		self.n = self.n_feats * self.n_window
		self.generator = nn.Sequential(
			nn.Flatten(),
			nn.Linear(self.n, self.n_hidden), nn.LeakyReLU(True),
			nn.Linear(self.n_hidden, self.n_hidden), nn.LeakyReLU(True),
			nn.Linear(self.n_hidden, self.n), nn.Sigmoid(),
		)
		self.discriminator = nn.Sequential(
			nn.Flatten(),
			nn.Linear(self.n, self.n_hidden), nn.LeakyReLU(True),
			nn.Linear(self.n_hidden, self.n_hidden), nn.LeakyReLU(True),
			nn.Linear(self.n_hidden, 1), nn.Sigmoid(),
		)

	def forward(self, g):
		## Generate
		z = self.generator(g.view(1,-1))
		## Discriminator
		real_score = self.discriminator(g.view(1,-1))
		fake_score = self.discriminator(z.view(1,-1))
		return z.view(-1), real_score.view(-1), fake_score.view(-1)

# Proposed Model (VLDB 22)
class TranAD_Basic(nn.Module):
	def __init__(self, feats):
		super(TranAD_Basic, self).__init__()
		self.name = 'TranAD_Basic'
		self.lr = lr
		self.batch = 128
		self.n_feats = feats
		self.n_window = 10
		self.n = self.n_feats * self.n_window
		self.pos_encoder = PositionalEncoding(feats, 0.1, self.n_window)
		encoder_layers = TransformerEncoderLayer(d_model=feats, nhead=feats, dim_feedforward=16, dropout=0.1)
		self.transformer_encoder = TransformerEncoder(encoder_layers, 1)
		decoder_layers = TransformerDecoderLayer(d_model=feats, nhead=feats, dim_feedforward=16, dropout=0.1)
		self.transformer_decoder = TransformerDecoder(decoder_layers, 1)
		self.fcn = nn.Sigmoid()

	def forward(self, src, tgt):
		src = src * math.sqrt(self.n_feats)
		src = self.pos_encoder(src)
		memory = self.transformer_encoder(src)
		x = self.transformer_decoder(tgt, memory)
		x = self.fcn(x)
		return x

# Proposed Model (FCN) + Self Conditioning + Adversarial + MAML (VLDB 22)
class TranAD_Transformer(nn.Module):
	def __init__(self, feats):
		super(TranAD_Transformer, self).__init__()
		self.name = 'TranAD_Transformer'
		self.lr = lr
		self.batch = 128
		self.n_feats = feats
		self.n_hidden = 8
		self.n_window = 10
		self.n = 2 * self.n_feats * self.n_window
		self.transformer_encoder = nn.Sequential(
			nn.Linear(self.n, self.n_hidden), nn.ReLU(True),
			nn.Linear(self.n_hidden, self.n), nn.ReLU(True))
		self.transformer_decoder1 = nn.Sequential(
			nn.Linear(self.n, self.n_hidden), nn.ReLU(True),
			nn.Linear(self.n_hidden, 2 * feats), nn.ReLU(True))
		self.transformer_decoder2 = nn.Sequential(
			nn.Linear(self.n, self.n_hidden), nn.ReLU(True),
			nn.Linear(self.n_hidden, 2 * feats), nn.ReLU(True))
		self.fcn = nn.Sequential(nn.Linear(2 * feats, feats), nn.Sigmoid())

	def encode(self, src, c, tgt):
		src = torch.cat((src, c), dim=2)
		src = src.permute(1, 0, 2).flatten(start_dim=1)
		tgt = self.transformer_encoder(src)
		return tgt

	def forward(self, src, tgt):
		# Phase 1 - Without anomaly scores
		c = torch.zeros_like(src)
		x1 = self.transformer_decoder1(self.encode(src, c, tgt))
		x1 = x1.reshape(-1, 1, 2*self.n_feats).permute(1, 0, 2)
		x1 = self.fcn(x1)
		# Phase 2 - With anomaly scores
		c = (x1 - src) ** 2
		x2 = self.transformer_decoder2(self.encode(src, c, tgt))
		x2 = x2.reshape(-1, 1, 2*self.n_feats).permute(1, 0, 2)
		x2 = self.fcn(x2)
		return x1, x2

# Proposed Model + Self Conditioning + MAML (VLDB 22)
class TranAD_Adversarial(nn.Module):
	def __init__(self, feats):
		super(TranAD_Adversarial, self).__init__()
		self.name = 'TranAD_Adversarial'
		self.lr = lr
		self.batch = 128
		self.n_feats = feats
		self.n_window = 10
		self.n = self.n_feats * self.n_window
		self.pos_encoder = PositionalEncoding(2 * feats, 0.1, self.n_window)
		encoder_layers = TransformerEncoderLayer(d_model=2 * feats, nhead=feats, dim_feedforward=16, dropout=0.1)
		self.transformer_encoder = TransformerEncoder(encoder_layers, 1)
		decoder_layers = TransformerDecoderLayer(d_model=2 * feats, nhead=feats, dim_feedforward=16, dropout=0.1)
		self.transformer_decoder = TransformerDecoder(decoder_layers, 1)
		self.fcn = nn.Sequential(nn.Linear(2 * feats, feats), nn.Sigmoid())

	def encode_decode(self, src, c, tgt):
		src = torch.cat((src, c), dim=2)
		src = src * math.sqrt(self.n_feats)
		src = self.pos_encoder(src)
		memory = self.transformer_encoder(src)
		tgt = tgt.repeat(1, 1, 2)
		x = self.transformer_decoder(tgt, memory)
		x = self.fcn(x)
		return x

	def forward(self, src, tgt):
		# Phase 1 - Without anomaly scores
		c = torch.zeros_like(src)
		x = self.encode_decode(src, c, tgt)
		# Phase 2 - With anomaly scores
		c = (x - src) ** 2
		x = self.encode_decode(src, c, tgt)
		return x

# Proposed Model + Adversarial + MAML (VLDB 22)
class TranAD_SelfConditioning(nn.Module):
	def __init__(self, feats):
		super(TranAD_SelfConditioning, self).__init__()
		self.name = 'TranAD_SelfConditioning'
		self.lr = lr
		self.batch = 128
		self.n_feats = feats
		self.n_window = 10
		self.n = self.n_feats * self.n_window
		self.pos_encoder = PositionalEncoding(2 * feats, 0.1, self.n_window)
		encoder_layers = TransformerEncoderLayer(d_model=2 * feats, nhead=feats, dim_feedforward=16, dropout=0.1)
		self.transformer_encoder = TransformerEncoder(encoder_layers, 1)
		decoder_layers1 = TransformerDecoderLayer(d_model=2 * feats, nhead=feats, dim_feedforward=16, dropout=0.1)
		self.transformer_decoder1 = TransformerDecoder(decoder_layers1, 1)
		decoder_layers2 = TransformerDecoderLayer(d_model=2 * feats, nhead=feats, dim_feedforward=16, dropout=0.1)
		self.transformer_decoder2 = TransformerDecoder(decoder_layers2, 1)
		self.fcn = nn.Sequential(nn.Linear(2 * feats, feats), nn.Sigmoid())

	def encode(self, src, c, tgt):
		src = torch.cat((src, c), dim=2)
		src = src * math.sqrt(self.n_feats)
		src = self.pos_encoder(src)
		memory = self.transformer_encoder(src)
		tgt = tgt.repeat(1, 1, 2)
		return tgt, memory

	def forward(self, src, tgt):
		# Phase 1 - Without anomaly scores
		c = torch.zeros_like(src)
		x1 = self.fcn(self.transformer_decoder1(*self.encode(src, c, tgt)))
		# Phase 2 - With anomaly scores
		x2 = self.fcn(self.transformer_decoder2(*self.encode(src, c, tgt)))
		return x1, x2

DIMS = 6#待修改

# Proposed Model + Self Conditioning + Adversarial + MAML (VLDB 22)
class TranAD(nn.Module):
	def __init__(self, feats):
		super(TranAD, self).__init__()
		self.name = 'TranAD'
		self.lr = lr
		self.batch = 128
		self.n_feats = DIMS
		self.n_window = 50
		self.n = self.n_feats * self.n_window
		self.pos_encoder = PositionalEncoding(2 * self.n_feats, 0.1, self.n_window)
		encoder_layers = TransformerEncoderLayer(d_model=2 * self.n_feats, nhead=self.n_feats, dim_feedforward=16, dropout=0.1)
		self.transformer_encoder = TransformerEncoder(encoder_layers, 1)
		decoder_layers1 = TransformerDecoderLayer(d_model=2 * self.n_feats, nhead=self.n_feats, dim_feedforward=16, dropout=0.1)
		self.transformer_decoder1 = TransformerDecoder(decoder_layers1, 1)
		decoder_layers2 = TransformerDecoderLayer(d_model=2 * self.n_feats, nhead=self.n_feats, dim_feedforward=16, dropout=0.1)
		self.transformer_decoder2 = TransformerDecoder(decoder_layers2, 1)
		self.fcn = nn.Sequential(nn.Linear(2 * self.n_feats, self.n_feats), nn.Sigmoid())
		#self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
	def encode(self, src, c, tgt):
		src = torch.cat((src, c), dim=2)
		src = src * math.sqrt(self.n_feats)
		src = self.pos_encoder(src)
		memory = self.transformer_encoder(src)
		tgt = tgt.repeat(1, 1, 2)
		return tgt, memory

	def forward(self, src, tgt):
		# Phase 1 - Without anomaly scores
		c = torch.zeros_like(src)
		x1 = self.fcn(self.transformer_decoder1(*self.encode(src, c, tgt)))
		# Phase 2 - With anomaly scores
		c = (x1 - src) ** 2
		x2 = self.fcn(self.transformer_decoder2(*self.encode(src, c, tgt)))
		return x1, x2


from torch.nn import Transformer

class VAE(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, transformer_encoder, transformer_decoder):
        super(VAE, self).__init__()
        self.transformer_encoder = transformer_encoder
        self.transformer_decoder = transformer_decoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim * 2)  # mean and log variance
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()
        )
	

    def encode(self, src, tgt):
        src_diff = torch.diff(src, dim=2)
		# Pad the diff tensor to match the original size
        src_diff = nn.functional.pad(src_diff, (0, 1))
        src_diff = torch.cat((src, src_diff), dim=2)
        src_diff = src_diff * math.sqrt(self.n_feats)
        src_diff = self.pos_encoder(src_diff)
        memory = self.transformer_encoder(src_diff)
        memory = src_diff
        tgt = tgt.repeat(1, 1, 2)
        return tgt, memory
	
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
	
    def forward(self, src, tgt):
        x = src
        tgt, memory = self.encode(src, tgt)  # Call the encode method here
        x = self.transformer_encoder(x)
        mu, logvar = self.encoder(x).chunk(2, dim=-1)
        z = self.reparameterize(mu, logvar)
        z = self.transformer_decoder(z, tgt)  # Pass the memory sequence to the decoder
        return self.decoder(z), mu, logvar

class TransformerVAE(nn.Module):

	def __init__(self, feats):
		self.name = 'TransformerVAE'
		self.lr = lr
		self.batch = 128
		self.n_feats = feats
		self.n_window = 50
		self.n = self.n_feats * self.n_window
		hidden_dim = 64
		latent_dim = 32
		nhead=1
		num_layers=2
		super(TransformerVAE, self).__init__()

		self.pos_encoder = PositionalEncoding(2 * feats, 0.1, self.n_window)
		encoder_layers = TransformerEncoderLayer(d_model=2 * feats, nhead=feats, dim_feedforward=16, dropout=0.1)
		self.transformer_encoder = TransformerEncoder(encoder_layers, 1)
		decoder_layers = TransformerDecoderLayer(d_model=2 * feats, nhead=feats, dim_feedforward=16, dropout=0.1)
		self.transformer_decoder = TransformerDecoder(decoder_layers, 1)

		# self.vae = VAE(feats*2, hidden_dim, latent_dim, transformer_encoder, transformer_decoder)
		# self.fcn = nn.Sequential(nn.Linear(2 * feats, feats), nn.Sigmoid())

		self.fcn = nn.Sequential(
    		nn.Linear(2 * feats, hidden_dim),
    		nn.ReLU(),
    		nn.Linear(hidden_dim, feats),
    		nn.Sigmoid()
		)

		self.encoder = nn.Sequential(
            nn.Linear(2 * feats, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim * 2)  # mean and log variance
        )

		self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * feats),
            nn.Sigmoid()
        )
	
	def encode(self, src, tgt):
		src_diff = torch.diff(src, dim=2)
		# Pad the diff tensor to match the original size
		src_diff = nn.functional.pad(src_diff, (0, 1))
		src_diff = torch.cat((src, src_diff), dim=2)
		src_diff = src_diff * math.sqrt(self.n_feats)
		tgt = src_diff
		src_diff = self.pos_encoder(src_diff)
		memory = self.transformer_encoder(src_diff)
		#memory = src_diff
		#tgt = tgt.repeat(1, 1, 2)
		return tgt, memory


	def reparameterize(self, mu, logvar):
		std = torch.exp(0.5 * logvar)
		eps = torch.randn_like(std)
		return mu + eps * std
	
	# def forward(self, src, tgt):
	# 	print(src.shape)
	# 	print(tgt.shape)
	# 	tgt, memory = self.encode(src, tgt)  # Call the encode method here
	# 	print(tgt.shape)
	# 	print(memory.shape)
	# 	out = self.vae( memory,tgt)  # Pass the memory sequence to the VAE


	# 	x = self.transformer_encoder(x)
	# 	mu, logvar = self.encoder(x).chunk(2, dim=-1)
	# 	z = self.reparameterize(mu, logvar)
	# 	z = self.transformer_decoder(z, tgt)  # Pass the memory sequence to the decoder
	# 	z, mu, logvar = self.decoder(z), mu, logvar
	# 	return self.fcn(z) ,mu, logvar

	def forward(self, src, tgt):
    # Encode the input
		tgt, memory = self.encode(src, tgt)  # Call the encode method here
    # Pass the encoded memory through the VAE encoder
		mu, logvar = self.encoder(memory).chunk(2, dim=-1)
    # Reparameterize to get the latent variable z
		z = self.reparameterize(mu, logvar)
    # Decode the latent variable using the VAE decoder
		z_decoded = self.decoder(z)
    # Pass the decoded latent variable through the Transformer decoder
		out = self.transformer_decoder(z_decoded, tgt)
    # Apply the fully connected network
		out = self.fcn(out)
		return out, mu, logvar


class moving_avg(nn.Module):
    """
    Downsample series using an average pooling
    """
    def __init__(self):
        super(moving_avg, self).__init__()

    def forward(self, x, scale=1):
        if x is None:
            return None
        x = nn.functional.avg_pool1d(x.permute(0, 2, 1), scale, scale)
        x = x.permute(0, 2, 1)
        return x

import torch.nn.functional as F

class Upsample(nn.Module):
    """
    Upsample series using interpolation
    """
    def __init__(self):
        super(Upsample, self).__init__()

    def forward(self, x, scale=2):
        if x is None:
            return None
        # 注意，我们需要在插值之前增加一个假的通道维度，然后在插值之后再删除它
        x = x.unsqueeze(1)  # 增加一个假的通道维度
        x = F.interpolate(x, scale_factor=scale, mode='linear')
        x = x.squeeze(1)  # 删除假的通道维度
        return x

# class TransformerBasicBottleneckScaling(nn.Module):
# 	def __init__(self, feats):
# 		super(TransformerBasicBottleneckScaling, self).__init__()
# 		self.name = 'TransformerBasicBottleneckScaling'
# 		self.patch = [1,2]
# 		# 使用numpy的cumprod函数计算累积乘积
# 		self.d_patch = np.cumprod(self.patch)

# 		self.d_patch = self.d_patch[::-1]
# 		self.up_patch = self.patch[::-1]
# 		self.lr = lr
# 		self.batch = 50
# 		self.n_feats = feats
# 		self.n_window = 64
# 		self.scale = 16
# 		self.linear_layer = nn.Linear(feats, self.scale*feats)
# 		self.output_layer = nn.Linear(feats, feats)
# 		self.pos_encoder = PositionalEncoding(feats, 0.1, self.n_window)
# 		encoder_layers = TransformerEncoderLayer(d_model=feats, nhead=feats, dim_feedforward=256, dropout=0.1)
# 		self.transformer_encoder = TransformerEncoder(encoder_layers, 1)
# 		decoder_layers = TransformerDecoderLayer(d_model=feats, nhead=feats, dim_feedforward=256, dropout=0.1)
# 		self.transformer_decoder = TransformerDecoder(decoder_layers, 1)
# 		self.fcn = nn.Sigmoid()
# 		self.mv = moving_avg()
# 		self.up = nn.Upsample( scale_factor=2, mode='linear')
# 	def forward(self, src, tgt):
# 		#print(src.shape)
# 		src = self.pos_encoder(src)
# 		src_scale = src
# 		# batch x t x d
# 		for patch in self.patch:
# 			src_scale = self.mv(src_scale, patch)
# 			memory = self.transformer_encoder(src_scale) 
# 		#x = torch.mean(memory, dim=1, keepdim=True)
# 		x = memory
# 		for i, patch in enumerate(self.d_patch):
# 			tgt1 = self.mv(tgt, patch)
# 			#print(i)
# 			#print(tgt1.shape)
# 			#print(x.shape)
# 			x = self.transformer_decoder(tgt1, x)
# 			#print(x.shape)
# 			UP = nn.Upsample( scale_factor=self.up_patch[i], mode='linear')
# 			x = UP(x.detach().permute(0,2,1)).permute(0,2,1)
# 		x = self.output_layer(x)
# 		x = self.fcn(x)
# 		return x

class TransformerBasicBottleneckScaling(nn.Module):
	def __init__(self, feats):
		super(TransformerBasicBottleneckScaling, self).__init__()
		self.name = 'TransformerBasicBottleneckScaling'
		self.lr = lr
		self.batch = 128
		self.n_feats = DIMS
		self.n_window = 50
		self.scale = 16
		self.linear_layer = nn.Linear(self.n_feats, self.n_feats*self.scale)
		self.output_layer = nn.Linear(self.n_feats*self.scale, self.n_feats)
		self.pos_encoder = PositionalEncoding(self.n_feats*self.scale, 0.1, self.n_window, batch_first=True)
		encoder_layers = TransformerEncoderLayer(d_model=self.n_feats*self.scale, nhead=self.n_feats,dim_feedforward=256, dropout=0.1,batch_first=True)
		self.transformer_encoder = TransformerEncoder(encoder_layers, 1)
		decoder_layers = TransformerDecoderLayer(d_model=self.n_feats*self.scale, nhead=self.n_feats,dim_feedforward=256, dropout=0.1,batch_first=True)
		self.transformer_decoder = TransformerDecoder(decoder_layers, 1)
		self.fcn = nn.Sigmoid()

	def forward(self, src, tgt):
		model_dim = self.scale * self.n_feats
		src = self.linear_layer(src)
		src = src * math.sqrt(model_dim)
		src = self.pos_encoder(src)
		# batch x t x d
		memory = self.transformer_encoder(src)
		# batch x 1 x d
		z = torch.mean(memory, dim=1, keepdim=True)
		#z = memory
		tgt = self.linear_layer(tgt)
		tgt = tgt * math.sqrt(model_dim)
		x = self.transformer_decoder(tgt, z)
		x = self.output_layer(x)
		x = self.fcn(x)
		return x

class CrossDimensionAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout):
        super(CrossDimensionAttention, self).__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout)

    def forward(self, query, key, value, mask=None):
        attention_output, _ = self.self_attn(query, key, value, attn_mask=mask)
        return attention_output

class CrossDimensionAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout):
        super(CrossDimensionAttention, self).__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.softmax = nn.Softmax(dim=-1)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, query, key1, value1, key2, value2):
        # 为query, key1, value1, key2, value2 分别计算Q, K1, V1 和 K2, V2
        Q = self.qkv(query).chunk(3, dim=-1)[0]
        _, K1, V1 = self.qkv(key1).chunk(3, dim=-1)
        _, K2, V2 = self.qkv(key2).chunk(3, dim=-1)

        # 计算注意力分数
        attn_scores_1 = self.softmax(torch.matmul(Q, K1.transpose(-2, -1)) / math.sqrt(self.d_model))
        attn_scores_2 = self.softmax(torch.matmul(Q, K2.transpose(-2, -1)) / math.sqrt(self.d_model))

        # 应用注意力分数到V1和V2
        attn_output_1 = torch.matmul(attn_scores_1, V1)
        attn_output_2 = torch.matmul(attn_scores_2, V2)

        # 应用投影层
        output_1 = self.proj(attn_output_1)
        output_2 = self.proj(attn_output_2)

		# 添加激活层
        # activation_fn = nn.ReLU()  # 选择ReLU作为激活函数
        # output_1 = activation_fn(output_1)
        # output_2 = activation_fn(output_2)

        return output_1, output_2


class TransformerEncoderLayer02(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=16, dropout=0,batch_first=False):
        super(TransformerEncoderLayer02, self).__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.LeakyReLU(True)
        self.batch_first = batch_first
    def forward(self, src, src02, src_mask=None, src_key_padding_mask=None):
        if self.batch_first:
              src = src.transpose(0, 1)
        src2 = self.self_attn(src, src02, src02)[0]
        src = src + self.dropout1(src2)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        if self.batch_first:
              src = src.transpose(0, 1)
        return src

# 引入转速过载数据，加入多维注意力
class TransformerBasicBottleneckScaling01(nn.Module):
	def __init__(self, feats):
		super(TransformerBasicBottleneckScaling01, self).__init__()
		self.name = 'TransformerBasicBottleneckScaling01'
		self.lr = lr
		print(self.name)
		self.batch = 128
		self.n_feats = DIMS
		self.n_window = 50
		self.scale = 16
		self.linear_layer01 = nn.Linear(self.n_feats, self.n_feats*self.scale)
		self.linear_layer02 = nn.Linear(2, self.n_feats*self.scale) # 转速数据
		self.linear_layer03 = nn.Linear(3, self.n_feats*self.scale) # 过载数据
		self.output_layer = nn.Linear(self.n_feats*self.scale, self.n_feats)
		self.pos_encoder = PositionalEncoding(self.n_feats*self.scale, 0.1, self.n_window,batch_first=True)
		encoder_layers = TransformerEncoderLayer(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.encoder_layers02 = TransformerEncoderLayer02(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.transformer_encoder = TransformerEncoder(encoder_layers, 1)
		decoder_layers = TransformerDecoderLayer(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.transformer_decoder = TransformerDecoder(decoder_layers, 1)
		self.fcn = nn.Sigmoid()
		self.cross_dim_attention = CrossDimensionAttention(self.n_feats*self.scale, self.n_feats, dropout=0.1)  # 初始化跨维度注意力层

	def forward(self, src1, src2, src3, tgt):
		#print("src1:"+str(src1.shape))
		model_dim = self.n_feats*self.scale
		src1 = self.linear_layer01(src1)
		src2 = self.linear_layer02(src2)
		src3 = self.linear_layer03(src3)

		src1 = src1 * math.sqrt(model_dim)
		src2 = src2 * math.sqrt(model_dim)
		src3 = src3 * math.sqrt(model_dim)

		src1 = self.pos_encoder(src1)
		# batch x t x d
		memory = self.transformer_encoder(src1)
		# batch x 1 x d
		#z = torch.mean(memory, dim=1, keepdim=True)

		# 跨维度注意力层
		batch_size, seq_length, d_model = memory.size()

        # 准备跨维度注意力层的输入
		key1 = self.pos_encoder(src2)
		value1 = key1  # 假设键和值相同
		key2 = self.pos_encoder(src3)
		value2 = key2  # 假设键和值相同

        # # 应用跨维度注意力层
		# cross_dim_output_1, cross_dim_output_2 = self.cross_dim_attention(memory, key1, value1, key2, value2)
        
		cross_dim_output_1 = self.encoder_layers02(memory, key1)
		cross_dim_output_2 = self.encoder_layers02(memory, key2)

		# 计算加权因子，这里简化为平均注意力分数
		attention_scores_1 = torch.mean(cross_dim_output_1, dim=1)  # 计算每个样本的平均注意力分数
		attention_scores_2 = torch.mean(cross_dim_output_2, dim=1)  # 计算每个样本的平均注意力分数
        # 将加权因子扩展为与memory相同的形状
		alpha_1 = attention_scores_1.unsqueeze(1).expand(-1, seq_length, -1)*0.1
		alpha_2 = attention_scores_2.unsqueeze(1).expand(-1, seq_length, -1)*0.1

        # 使用加权因子更新memory
		weighted_cross_dim_output_1 = alpha_1 * cross_dim_output_1
		weighted_cross_dim_output_2 = alpha_2 * cross_dim_output_2
		memory = memory + weighted_cross_dim_output_1 + weighted_cross_dim_output_2

        # 更新memory
		# memory = memory + cross_dim_output_1 + cross_dim_output_2  # 将跨维度注意力层的输出与原始memory合并
		# z = memory
		z = torch.mean(memory, dim=1, keepdim=True)
		tgt = self.linear_layer01(tgt)
		tgt = tgt * math.sqrt(model_dim)

		x = self.transformer_decoder(tgt, z)
		x = self.output_layer(x)
		x = self.fcn(x)
		return x

# 更改权重因子
class TransformerBasicBottleneckScaling0200(nn.Module):
	def __init__(self, feats):
		super(TransformerBasicBottleneckScaling0200, self).__init__()
		self.name = 'TransformerBasicBottleneckScaling0200'
		self.lr = lr
		self.batch = 128
		self.n_feats = DIMS
		self.n_window = 50
		self.scale = 16
		self.linear_layer01 = nn.Linear(self.n_feats+1, self.n_feats*self.scale)
		self.linear_layer02 = nn.Linear(2, self.n_feats*self.scale) # 转速数据
		self.linear_layer03 = nn.Linear(3, self.n_feats*self.scale) # 过载数据
		self.output_layer = nn.Linear(self.n_feats*self.scale, self.n_feats)
		self.pos_encoder = PositionalEncoding(self.n_feats*self.scale, 0.1, self.n_window,batch_first=True)
		encoder_layers = TransformerEncoderLayer(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.encoder_layers02 = TransformerEncoderLayer02(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.transformer_encoder = TransformerEncoder(encoder_layers, 1)
		decoder_layers = TransformerDecoderLayer(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.transformer_decoder = TransformerDecoder(decoder_layers, 1)
		self.fcn = nn.Sigmoid()
		self.cross_dim_attention = CrossDimensionAttention(self.n_feats*self.scale, self.n_feats, dropout=0.1)  # 初始化跨维度注意力层

	def forward(self, src1, src2, src3, tgt):
		model_dim = self.n_feats*self.scale

		temp = abs(src1[:,:,4] - src1[:,:,5])# 加入56油箱之差绝对值
		# print("temp:"+str(temp.shape))
		# print("src1:"+str(src1.shape))
		src1 = torch.cat((src1, temp.unsqueeze(2)), dim=2)

		src1 = self.linear_layer01(src1)
		src2 = self.linear_layer02(src2)
		src3 = self.linear_layer03(src3)

		src1 = src1 * math.sqrt(model_dim)
		src2 = src2 * math.sqrt(model_dim)
		src3 = src3 * math.sqrt(model_dim)

		src1 = self.pos_encoder(src1)
		# batch x t x d
		memory = self.transformer_encoder(src1)
		# batch x 1 x d
		#z = torch.mean(memory, dim=1, keepdim=True)

		# 跨维度注意力层
		batch_size, seq_length, d_model = memory.size()

        # 准备跨维度注意力层的输入
		key1 = self.pos_encoder(src2)
		value1 = key1  # 假设键和值相同
		key2 = self.pos_encoder(src3)
		value2 = key2  # 假设键和值相同

        # # 应用跨维度注意力层
		# cross_dim_output_1, cross_dim_output_2 = self.cross_dim_attention(memory, key1, value1, key2, value2)
        
		cross_dim_output_1 = self.encoder_layers02(memory, key1)
		cross_dim_output_2 = self.encoder_layers02(memory, key2)

		# # 计算加权因子，这里简化为平均注意力分数
		# attention_scores_1 = torch.mean(cross_dim_output_1, dim=1)  # 计算每个样本的平均注意力分数
		# attention_scores_2 = torch.mean(cross_dim_output_2, dim=1)  # 计算每个样本的平均注意力分数
        # # 将加权因子扩展为与memory相同的形状
		# alpha_1 = attention_scores_1.unsqueeze(1).expand(-1, seq_length, -1)*0.1
		# alpha_2 = attention_scores_2.unsqueeze(1).expand(-1, seq_length, -1)*0.1

        # # 使用加权因子更新memory
		# weighted_cross_dim_output_1 = alpha_1 * cross_dim_output_1
		# weighted_cross_dim_output_2 = alpha_2 * cross_dim_output_2


		# 使用注意力分数作为权重
		attention_weights_1 = torch.softmax(cross_dim_output_1, dim=1)
		attention_weights_2 = torch.softmax(cross_dim_output_2, dim=1)

		# 使用加权因子更新memory
		weighted_cross_dim_output_1 = (attention_weights_1 * cross_dim_output_1)
		weighted_cross_dim_output_2 = (attention_weights_2 * cross_dim_output_2)
		#print("weighted_cross_dim_output_1:"+str(weighted_cross_dim_output_1.shape))
		memory = memory + weighted_cross_dim_output_1 + weighted_cross_dim_output_2

        # 更新memory
		# memory = memory + cross_dim_output_1 + cross_dim_output_2  # 将跨维度注意力层的输出与原始memory合并
		# z = memory
		z = torch.mean(memory, dim=1, keepdim=True)

		temp = abs(tgt[:,:,4] - tgt[:,:,5])# 加入56油箱之差绝对值
		tgt = torch.cat((tgt, temp.unsqueeze(2)), dim=2)
		tgt = self.linear_layer01(tgt)
		tgt = tgt * math.sqrt(model_dim)

		x = self.transformer_decoder(tgt, z)
		x = self.output_layer(x)
		x = self.fcn(x)
		return x


class TransformerBasicBottleneckScaling03(nn.Module):
	def __init__(self, feats , num_flights1, max_len_per_flight1,num_flights2, max_len_per_flight2):
		super(TransformerBasicBottleneckScaling03, self).__init__()
		self.name = 'TransformerBasicBottleneckScaling03'
		self.lr = lr
		self.batch = 128
		self.n_feats = DIMS
		self.n_window = 50
		self.scale = 16
		self.linear_layer01 = nn.Linear(self.n_feats+1, self.n_feats*self.scale)
		self.linear_layer02 = nn.Linear(2, self.n_feats*self.scale) # 转速数据
		self.linear_layer03 = nn.Linear(3, self.n_feats*self.scale) # 过载数据
		self.output_layer = nn.Linear(self.n_feats*self.scale, self.n_feats)

		self.pos_encoder1 = MultiFlightPositionalEncoding(self.n_feats*self.scale, num_flights1, max_len_per_flight1 , 0.1,self.n_window)# 训练集
		self.pos_encoder2 = MultiFlightPositionalEncoding(self.n_feats*self.scale, num_flights2, max_len_per_flight2 , 0.1,self.n_window)# 测试集
		encoder_layers = TransformerEncoderLayer(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.encoder_layers02 = TransformerEncoderLayer02(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.transformer_encoder = TransformerEncoder(encoder_layers, 1)
		decoder_layers = TransformerDecoderLayer(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.transformer_decoder = TransformerDecoder(decoder_layers, 1)
		self.fcn = nn.Sigmoid()
		self.cross_dim_attention = CrossDimensionAttention(self.n_feats*self.scale, self.n_feats, dropout=0.1)  # 初始化跨维度注意力层

	def forward(self, src1, src2, src3, src4, tgt): #src4代表架次信息
		model_dim = self.n_feats*self.scale
		src4 = src4[:,0,0].long().squeeze() # 架次信息
		temp = abs(src1[:,:,4] - src1[:,:,5])# 加入56油箱之差绝对值
		# print("temp:"+str(temp.shape))
		# print("src1:"+str(src1.shape))
		src1 = torch.cat((src1, temp.unsqueeze(2)), dim=2)

		src1 = self.linear_layer01(src1)
		src2 = self.linear_layer02(src2)
		src3 = self.linear_layer03(src3)

		src1 = src1 * math.sqrt(model_dim)
		src2 = src2 * math.sqrt(model_dim)
		src3 = src3 * math.sqrt(model_dim)
		if self.training:
			src1 = self.pos_encoder1(src1, src4)
		else:
			src1 = self.pos_encoder2(src1, src4)
		# batch x t x d
		memory = self.transformer_encoder(src1)
		# batch x 1 x d
		#z = torch.mean(memory, dim=1, keepdim=True)

		# 跨维度注意力层
		batch_size, seq_length, d_model = memory.size()

        # 准备跨维度注意力层的输入
		if self.training:
			key1 = self.pos_encoder1(src2, src4)
		else:
			key1 = self.pos_encoder2(src2, src4)
		value1 = key1  # 假设键和值相同

		if self.training:
			key2 = self.pos_encoder1(src3, src4)
		else:
			key2 = self.pos_encoder2(src3, src4)
		value2 = key2  # 假设键和值相同

        # # 应用跨维度注意力层
		# cross_dim_output_1, cross_dim_output_2 = self.cross_dim_attention(memory, key1, value1, key2, value2)
        
		cross_dim_output_1 = self.encoder_layers02(memory, key1)
		cross_dim_output_2 = self.encoder_layers02(memory, key2)

		# 使用注意力分数作为权重
		attention_weights_1 = torch.softmax(cross_dim_output_1, dim=1)
		attention_weights_2 = torch.softmax(cross_dim_output_2, dim=1)
		#print("attention_weights_1:"+str(attention_weights_1.shape))

		# # 将注意力权重扩展到与memory相同的序列长度
		# attention_weights_1 = attention_weights_1.unsqueeze(2).expand(-1, -1, seq_length)
		# attention_weights_2 = attention_weights_2.unsqueeze(2).expand(-1, -1, seq_length)

		# 使用加权因子更新memory
		weighted_cross_dim_output_1 = (attention_weights_1 * cross_dim_output_1)
		weighted_cross_dim_output_2 = (attention_weights_2 * cross_dim_output_2)
		#print("weighted_cross_dim_output_1:"+str(weighted_cross_dim_output_1.shape))
		memory = memory + weighted_cross_dim_output_1 + weighted_cross_dim_output_2

        # 更新memory
		# memory = memory + cross_dim_output_1 + cross_dim_output_2  # 将跨维度注意力层的输出与原始memory合并
		# z = memory
		z = torch.mean(memory, dim=1, keepdim=True)

		temp = abs(tgt[:,:,4] - tgt[:,:,5])# 加入56油箱之差绝对值
		tgt = torch.cat((tgt, temp.unsqueeze(2)), dim=2)
		tgt = self.linear_layer01(tgt)
		tgt = tgt * math.sqrt(model_dim)

		x = self.transformer_decoder(tgt, z)
		x = self.output_layer(x)
		x = self.fcn(x)
		return x




# class MultiScaleTemporalPooling(nn.Module):
#     def __init__(self, scales):
#         super(MultiScaleTemporalPooling, self).__init__()
#         # 创建一个池化层列表，对每个目标尺度进行自适应平均池化
#         self.pools = nn.ModuleList([nn.AdaptiveAvgPool1d(output_size=s) for s in scales])

#     def forward(self, x):
#         # x shape: batch_size x sequence_length x channels
#         # 转换维度以适应池化层: batch_size x channels x sequence_length
#         x = x.permute(0, 2, 1)
        
#         # 对每个尺度进行池化操作
#         multiscale_outputs = [pool(x) for pool in self.pools]
        
#         # 将池化结果在最后一个维度（原序列长度维度）上拼接
#         output = torch.cat(multiscale_outputs, dim=2)
        
#         # 将结果的维度调换回原始排列: batch_size x new_sequence_length x channels
#         output = output.permute(0, 2, 1)
        
#         return output

class MultiScaleTemporalPooling(nn.Module):
    def __init__(self, scales):
        super(MultiScaleTemporalPooling, self).__init__()
        # 使用自适应平均池化和自适应最大池化
        self.pools = nn.ModuleList([])
        for s in scales:
            self.pools.append(nn.AdaptiveAvgPool1d(output_size=s))
            self.pools.append(nn.AdaptiveMaxPool1d(output_size=s))
        # 添加一个额外的池化层以将所有输出压缩到一个单一的时间步
        self.final_pool = nn.AdaptiveAvgPool1d(output_size=1)

    def forward(self, x):
        # 输入x的形状：batch_size x sequence_length x channels
        # 调整维度以适应池化层: batch_size x channels x sequence_length
        x = x.permute(0, 2, 1)

        # 对每个尺度进行池化操作
        multiscale_outputs = []
        for pool in self.pools:
            output = pool(x)  # 输出形状：batch_size x channels x output_size
            multiscale_outputs.append(output)

        # 将所有不同尺度的池化结果在sequence_length维度上拼接
        output = torch.cat(multiscale_outputs, dim=2)

        # 应用最终的池化层以将时间维度压缩到1
        output = self.final_pool(output)

        # 恢复维度到原始排列: batch_size x sequence_length x channels
        output = output.permute(0, 2, 1)

        return output

def enhanced_multiscale_aggregation(memory):
    seq_length = memory.size(1)
    
    # 定义要进行池化的尺度
    # scales = [seq_length // 16, seq_length // 8, seq_length // 4, seq_length // 2, seq_length]
    # scales = [seq_length // 8, seq_length // 4, seq_length // 2, seq_length] #不行
    scales = [seq_length // 8, seq_length]# 非常好
    # scales = [seq_length // 16, seq_length]
    pooled_avg = []
    pooled_max = []
    
    # 对每个尺度执行平均池化和最大池化
    for scale in scales:
        z_avg = torch.mean(memory[:, :scale, :], dim=1, keepdim=True)
        pooled_avg.append(z_avg)
        
        z_max, _ = torch.max(memory[:, :scale, :], dim=1, keepdim=True)
        pooled_max.append(z_max)
    
    # 结合所有尺度的平均池化和最大池化结果
    z_combined = torch.cat(pooled_avg + pooled_max, dim=1)

    return z_combined

# 目标：修改时间窗压缩

class TransformerBasicBottleneckScaling0500(nn.Module):
	def __init__(self, feats , num_flights1, max_len_per_flight1,num_flights2, max_len_per_flight2):
		super(TransformerBasicBottleneckScaling0500, self).__init__()
		self.name = 'TransformerBasicBottleneckScaling0500'
		self.lr = lr
		self.batch = 128
		self.n_feats = DIMS
		self.n_window = 50
		self.scale = 16
		self.maxflights = max(num_flights1 , num_flights2)
		self.linear_layer01 = nn.Linear(self.n_feats+1, self.n_feats*self.scale)
		self.linear_layer001 = nn.Linear(self.n_feats*self.scale + self.maxflights, self.n_feats*self.scale)
		self.linear_layer02 = nn.Linear(2, self.n_feats*self.scale) # 转速数据
		self.linear_layer03 = nn.Linear(3, self.n_feats*self.scale) # 过载数据
		self.output_layer = nn.Linear(self.n_feats*self.scale, self.n_feats)
		self.pos_encoder = PositionalEncoding(self.n_feats*self.scale, 0.1, self.n_window,batch_first=True)
		encoder_layers = TransformerEncoderLayer(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.encoder_layers02 = TransformerEncoderLayer02(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.transformer_encoder = TransformerEncoder(encoder_layers, 1)
		decoder_layers = TransformerDecoderLayer(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.transformer_decoder = TransformerDecoder(decoder_layers, 1)
		self.fcn = nn.Sigmoid()
		self.cross_dim_attention = CrossDimensionAttention(self.n_feats*self.scale, self.n_feats, dropout=0.1)  # 初始化跨维度注意力层
		#self.condition_embedding_dim = 16
		#self.conditionalencoding = ConditionalEncoding(self.maxflights, self.n_feats*self.scale, self.condition_embedding_dim)
	def forward(self, src1, src2, src3, src4, tgt): #src4代表架次信息
		model_dim = self.n_feats*self.scale
		#src4 = src4[:,0,0].long().squeeze() # 架次信息 （batch_size,)
		# src4_one_hot = F.one_hot(src4, num_classes=6).float()

		# src4_one_hot = src4_one_hot.unsqueeze(1).expand(-1, src1.size(1), -1)
		temp = abs(src1[:,:,4] - src1[:,:,5])# 加入56油箱之差绝对值
		# print("temp:"+str(temp.shape))
		# print("src1:"+str(src1.shape))
		src1 = torch.cat((src1, temp.unsqueeze(2)), dim=2)
		
		src1 = self.linear_layer01(src1)

		# src1 = torch.cat((src1, src4_one_hot), dim=2)
		#src1 = self.linear_layer001(src1)
		src2 = self.linear_layer02(src2)
		src3 = self.linear_layer03(src3)

		src1 = src1 * math.sqrt(model_dim)
		src2 = src2 * math.sqrt(model_dim)
		src3 = src3 * math.sqrt(model_dim)

		src1 = self.pos_encoder(src1)
		#src1 = self.conditionalencoding(src1, src4)
		# batch x t x d
		memory = self.transformer_encoder(src1)
		# batch x 1 x d
		#z = torch.mean(memory, dim=1, keepdim=True)

		# 跨维度注意力层
		batch_size, seq_length, d_model = memory.size()

        # 准备跨维度注意力层的输入
		key1 = self.pos_encoder(src2)
		#key1 = self.conditionalencoding(key1, src4)
		value1 = key1  # 假设键和值相同

		key2 = self.pos_encoder(src3)
		#key2 = self.conditionalencoding(key2, src4)
		value2 = key2  # 假设键和值相同

        # # 应用跨维度注意力层
		# cross_dim_output_1, cross_dim_output_2 = self.cross_dim_attention(memory, key1, value1, key2, value2)
        
		cross_dim_output_1 = self.encoder_layers02(memory, key1)
		cross_dim_output_2 = self.encoder_layers02(memory, key2)

		# 使用注意力分数作为权重
		attention_weights_1 = torch.softmax(cross_dim_output_1, dim=1)
		attention_weights_2 = torch.softmax(cross_dim_output_2, dim=1)
		#print("attention_weights_1:"+str(attention_weights_1.shape))

		# # 将注意力权重扩展到与memory相同的序列长度
		# attention_weights_1 = attention_weights_1.unsqueeze(2).expand(-1, -1, seq_length)
		# attention_weights_2 = attention_weights_2.unsqueeze(2).expand(-1, -1, seq_length)

		# 使用加权因子更新memory
		weighted_cross_dim_output_1 = (attention_weights_1 * cross_dim_output_1)
		weighted_cross_dim_output_2 = (attention_weights_2 * cross_dim_output_2)
		#print("weighted_cross_dim_output_1:"+str(weighted_cross_dim_output_1.shape))
		memory = memory + weighted_cross_dim_output_1 + weighted_cross_dim_output_2

        # 更新memory
		# memory = memory + cross_dim_output_1 + cross_dim_output_2  # 将跨维度注意力层的输出与原始memory合并
		# z = memory
		# z = torch.mean(memory, dim=1, keepdim=True)
		z = enhanced_multiscale_aggregation(memory)

		temp = abs(tgt[:,:,4] - tgt[:,:,5])# 加入56油箱之差绝对值
		tgt = torch.cat((tgt, temp.unsqueeze(2)), dim=2)
		# tgt = torch.cat((tgt, src4_one_hot), dim=2)
		tgt = self.linear_layer01(tgt)

		# tgt = torch.cat((tgt, src4_one_hot), dim=2)
		# tgt = self.linear_layer001(tgt)
		tgt = tgt * math.sqrt(model_dim)

		x = self.transformer_decoder(tgt, z)
		x = self.output_layer(x)
		x = self.fcn(x)
		return x



# class ConditionalEncoding(nn.Module):
#     def __init__(self, n_flights, sensor_feature_dim, condition_embedding_dim):
#         super(ConditionalEncoding, self).__init__()
#         self.condition_embedding = nn.Embedding(n_flights, condition_embedding_dim)
#         # 修改传感器特征变换层的输入维度，加上条件嵌入的维度
#         self.sensor_feature_transform = nn.Linear(sensor_feature_dim + condition_embedding_dim, sensor_feature_dim)

#     def forward(self, sensor_data, flight_ids):
#         # 架次ID转换成嵌入向量
#         flight_conditions = self.condition_embedding(flight_ids)  # flight_ids: (batch_size,)
        
#         # 将嵌入向量扩展至序列长度，并与传感器数据沿特征维度拼接
#         flight_conditions = flight_conditions.unsqueeze(1).expand(-1, sensor_data.size(1), -1)
#         sensor_data_with_condition = torch.cat((sensor_data, flight_conditions), dim=2)
        
#         # 通过一个线性层变换特征
#         sensor_data_transformed = self.sensor_feature_transform(sensor_data_with_condition)
#         return sensor_data_transformed

# class ConditionalEncoding(nn.Module): # 0501
#     def __init__(self, n_flights, sensor_feature_dim, condition_embedding_dim):
#         super(ConditionalEncoding, self).__init__()
#         self.condition_embedding_dim = condition_embedding_dim
#         self.condition_embedding = nn.Embedding(n_flights, condition_embedding_dim)
#         # 修改传感器特征变换层的输入维度，加上条件嵌入的维度
#         self.sensor_feature_transform = nn.Linear(sensor_feature_dim + condition_embedding_dim, sensor_feature_dim)

#     def forward(self, sensor_data, flight_ids):
# 		# 架次ID转换成嵌入向量
#         flight_conditions = self.condition_embedding(flight_ids)  # flight_ids: (batch_size,)

# 		# 缩放嵌入向量以控制其范围
#         scale = np.sqrt(self.condition_embedding_dim)
#         flight_conditions = flight_conditions * scale
		
# 		# 将嵌入向量扩展至序列长度，并与传感器数据沿特征维度拼接
#         flight_conditions = flight_conditions.unsqueeze(1).expand(-1, sensor_data.size(1), -1)
#         sensor_data_with_condition = torch.cat((sensor_data, flight_conditions), dim=2)
		
# 		# 通过一个线性层变换特征
#         sensor_data_transformed = self.sensor_feature_transform(sensor_data_with_condition)
#         return sensor_data_transformed

class ConditionalEncoding(nn.Module): # 0502
    def __init__(self, n_flights, sensor_feature_dim, condition_embedding_dim=64):
        super(ConditionalEncoding, self).__init__()
        self.condition_embedding_dim = condition_embedding_dim
        self.condition_embedding = nn.Embedding(n_flights, condition_embedding_dim)
        # 引入非线性变换和残差连接
        self.nonlinear_transform = nn.Sequential(
            nn.Linear(sensor_feature_dim + condition_embedding_dim, sensor_feature_dim * 2),
            nn.ReLU(),
            nn.Linear(sensor_feature_dim * 2, sensor_feature_dim)
        )
        # 动态缩放嵌入向量的权重
        self.scale_weight = nn.Parameter(torch.ones(1, condition_embedding_dim))
    
    def forward(self, sensor_data, flight_ids):
        # 架次ID转换成嵌入向量
        flight_conditions = self.condition_embedding(flight_ids)  # flight_ids: (batch_size,)
        
        # 动态缩放嵌入向量以控制其范围
        flight_conditions = flight_conditions * self.scale_weight
        
        # 将嵌入向量扩展至序列长度，并与传感器数据沿特征维度拼接
        flight_conditions = flight_conditions.unsqueeze(1).expand(-1, sensor_data.size(1), -1)
        sensor_data_with_condition = torch.cat((sensor_data, flight_conditions), dim=2)
        
        # 通过一个非线性变换层变换特征，并使用残差连接
        sensor_data_transformed = self.nonlinear_transform(sensor_data_with_condition) + sensor_data
        
        return sensor_data_transformed
# class ConditionalEncoding(nn.Module):# 05使用的
#     def __init__(self, n_flights, sensor_feature_dim, condition_embedding_dim=64):
#         super(ConditionalEncoding, self).__init__()
#         self.condition_embedding = nn.Embedding(n_flights, condition_embedding_dim)
#         # 增加嵌入维度以提供更多的表示空间
#         self.sensor_feature_transform_1 = nn.Linear(sensor_feature_dim + condition_embedding_dim, sensor_feature_dim * 2)
#         self.sensor_feature_transform_2 = nn.Linear(sensor_feature_dim * 2, sensor_feature_dim)
#         # 引入残差连接
#         self.residual_connection = nn.Linear(sensor_feature_dim, sensor_feature_dim)

#     def forward(self, sensor_data, flight_ids):
#         # 架次ID转换成嵌入向量
#         flight_conditions = self.condition_embedding(flight_ids)  # flight_ids: (batch_size,)
        
#         # 将嵌入向量扩展至序列长度，并与传感器数据沿特征维度拼接
#         flight_conditions = flight_conditions.unsqueeze(1).expand(-1, sensor_data.size(1), -1)
#         sensor_data_with_condition = torch.cat((sensor_data, flight_conditions), dim=2)
        
#         # 通过两个线性层变换特征，增加非线性能力
#         intermediate_output = F.relu(self.sensor_feature_transform_1(sensor_data_with_condition))
#         sensor_data_transformed = self.sensor_feature_transform_2(intermediate_output)
        
#         # 引入残差连接
#         residual = self.residual_connection(sensor_data)
#         output = sensor_data_transformed + residual
        
#         return output


#更合理的引入架次信息
class TransformerBasicBottleneckScaling05(nn.Module):
	def __init__(self, feats , num_flights1, max_len_per_flight1,num_flights2, max_len_per_flight2):
		super(TransformerBasicBottleneckScaling05, self).__init__()
		self.name = 'TransformerBasicBottleneckScaling05'
		self.lr = lr
		self.batch = 128
		self.n_feats = DIMS
		self.n_window = 50
		self.scale = 16
		self.maxflights = max(num_flights1 , num_flights2)
		self.linear_layer01 = nn.Linear(self.n_feats+1, self.n_feats*self.scale)
		self.linear_layer001 = nn.Linear(self.n_feats*self.scale + self.maxflights, self.n_feats*self.scale)
		self.linear_layer02 = nn.Linear(2, self.n_feats*self.scale) # 转速数据
		self.linear_layer03 = nn.Linear(3, self.n_feats*self.scale) # 过载数据
		self.output_layer = nn.Linear(self.n_feats*self.scale, self.n_feats)
		self.pos_encoder = PositionalEncoding(self.n_feats*self.scale, 0.1, self.n_window,batch_first=True)
		encoder_layers = TransformerEncoderLayer(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.encoder_layers02 = TransformerEncoderLayer02(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.transformer_encoder = TransformerEncoder(encoder_layers, 1)
		decoder_layers = TransformerDecoderLayer(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.transformer_decoder = TransformerDecoder(decoder_layers, 1)
		self.fcn = nn.Sigmoid()
		self.cross_dim_attention = CrossDimensionAttention(self.n_feats*self.scale, self.n_feats, dropout=0.1)  # 初始化跨维度注意力层
		self.condition_embedding_dim = 16
		self.conditionalencoding = ConditionalEncoding(self.maxflights, self.n_feats*self.scale, self.condition_embedding_dim)
	def forward(self, src1, src2, src3, src4, tgt): #src4代表架次信息
		model_dim = self.n_feats*self.scale
		src4 = src4[:,0,0].long().squeeze() # 架次信息 （batch_size,)
		# src4_one_hot = F.one_hot(src4, num_classes=6).float()

		# src4_one_hot = src4_one_hot.unsqueeze(1).expand(-1, src1.size(1), -1)
		temp = abs(src1[:,:,4] - src1[:,:,5])# 加入56油箱之差绝对值
		# print("temp:"+str(temp.shape))
		# print("src1:"+str(src1.shape))
		src1 = torch.cat((src1, temp.unsqueeze(2)), dim=2)
		
		src1 = self.linear_layer01(src1)

		# src1 = torch.cat((src1, src4_one_hot), dim=2)
		#src1 = self.linear_layer001(src1)
		src2 = self.linear_layer02(src2)
		src3 = self.linear_layer03(src3)

		src1 = src1 * math.sqrt(model_dim)
		src2 = src2 * math.sqrt(model_dim)
		src3 = src3 * math.sqrt(model_dim)

		src1 = self.pos_encoder(src1)
		src1 = self.conditionalencoding(src1, src4)
		# batch x t x d
		memory = self.transformer_encoder(src1)
		# batch x 1 x d
		#z = torch.mean(memory, dim=1, keepdim=True)

		# 跨维度注意力层
		batch_size, seq_length, d_model = memory.size()

        # 准备跨维度注意力层的输入
		key1 = self.pos_encoder(src2)
		#key1 = self.conditionalencoding(key1, src4)
		value1 = key1  # 假设键和值相同

		key2 = self.pos_encoder(src3)
		#key2 = self.conditionalencoding(key2, src4)
		value2 = key2  # 假设键和值相同

        # # 应用跨维度注意力层
		# cross_dim_output_1, cross_dim_output_2 = self.cross_dim_attention(memory, key1, value1, key2, value2)
        
		cross_dim_output_1 = self.encoder_layers02(memory, key1)
		cross_dim_output_2 = self.encoder_layers02(memory, key2)

		# 使用注意力分数作为权重
		attention_weights_1 = torch.softmax(cross_dim_output_1, dim=1)
		attention_weights_2 = torch.softmax(cross_dim_output_2, dim=1)
		#print("attention_weights_1:"+str(attention_weights_1.shape))

		# # 将注意力权重扩展到与memory相同的序列长度
		# attention_weights_1 = attention_weights_1.unsqueeze(2).expand(-1, -1, seq_length)
		# attention_weights_2 = attention_weights_2.unsqueeze(2).expand(-1, -1, seq_length)

		# 使用加权因子更新memory
		weighted_cross_dim_output_1 = (attention_weights_1 * cross_dim_output_1)
		weighted_cross_dim_output_2 = (attention_weights_2 * cross_dim_output_2)
		#print("weighted_cross_dim_output_1:"+str(weighted_cross_dim_output_1.shape))
		memory = memory + weighted_cross_dim_output_1 + weighted_cross_dim_output_2

        # 更新memory
		# memory = memory + cross_dim_output_1 + cross_dim_output_2  # 将跨维度注意力层的输出与原始memory合并
		# z = memory
		# z = torch.mean(memory, dim=1, keepdim=True)
		z = enhanced_multiscale_aggregation(memory)

		temp = abs(tgt[:,:,4] - tgt[:,:,5])# 加入56油箱之差绝对值
		tgt = torch.cat((tgt, temp.unsqueeze(2)), dim=2)
		# tgt = torch.cat((tgt, src4_one_hot), dim=2)
		tgt = self.linear_layer01(tgt)

		# tgt = torch.cat((tgt, src4_one_hot), dim=2)
		# tgt = self.linear_layer001(tgt)
		tgt = tgt * math.sqrt(model_dim)

		x = self.transformer_decoder(tgt, z)
		x = self.output_layer(x)
		x = self.fcn(x)
		return x

#更合理的引入架次信息
class TransformerBasicBottleneckScaling0501(nn.Module):
	def __init__(self, feats , num_flights1, max_len_per_flight1,num_flights2, max_len_per_flight2):
		super(TransformerBasicBottleneckScaling0501, self).__init__()
		self.name = 'TransformerBasicBottleneckScaling0501'
		self.lr = lr
		self.batch = 128
		self.n_feats = DIMS
		self.n_window = 50
		self.scale = 16
		self.maxflights = max(num_flights1 , num_flights2)
		self.linear_layer01 = nn.Linear(self.n_feats+1, self.n_feats*self.scale)
		self.linear_layer001 = nn.Linear(self.n_feats*self.scale + self.maxflights, self.n_feats*self.scale)
		self.linear_layer02 = nn.Linear(2, self.n_feats*self.scale) # 转速数据
		self.linear_layer03 = nn.Linear(3, self.n_feats*self.scale) # 过载数据
		self.output_layer = nn.Linear(self.n_feats*self.scale, self.n_feats)
		self.pos_encoder = PositionalEncoding(self.n_feats*self.scale, 0.1, self.n_window,batch_first=True)
		encoder_layers = TransformerEncoderLayer(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.encoder_layers02 = TransformerEncoderLayer02(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.transformer_encoder = TransformerEncoder(encoder_layers, 1)
		decoder_layers = TransformerDecoderLayer(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.transformer_decoder = TransformerDecoder(decoder_layers, 1)
		self.fcn = nn.Sigmoid()
		self.cross_dim_attention = CrossDimensionAttention(self.n_feats*self.scale, self.n_feats, dropout=0.1)  # 初始化跨维度注意力层
		self.condition_embedding_dim = 16
		self.conditionalencoding = ConditionalEncoding(self.maxflights, self.n_feats*self.scale, self.condition_embedding_dim)
	def forward(self, src1, src2, src3, src4, tgt): #src4代表架次信息
		model_dim = self.n_feats*self.scale
		src4 = src4[:,0,0].long().squeeze() # 架次信息 （batch_size,)
		# src4_one_hot = F.one_hot(src4, num_classes=6).float()

		# src4_one_hot = src4_one_hot.unsqueeze(1).expand(-1, src1.size(1), -1)
		temp = abs(src1[:,:,4] - src1[:,:,5])# 加入56油箱之差绝对值
		# print("temp:"+str(temp.shape))
		# print("src1:"+str(src1.shape))
		src1 = torch.cat((src1, temp.unsqueeze(2)), dim=2)
		
		src1 = self.linear_layer01(src1)

		# src1 = torch.cat((src1, src4_one_hot), dim=2)
		#src1 = self.linear_layer001(src1)
		src2 = self.linear_layer02(src2)
		src3 = self.linear_layer03(src3)

		src1 = src1 * math.sqrt(model_dim)
		src2 = src2 * math.sqrt(model_dim)
		src3 = src3 * math.sqrt(model_dim)

		src1 = self.pos_encoder(src1)
		src1 = self.conditionalencoding(src1, src4)
		# batch x t x d
		memory = self.transformer_encoder(src1)
		# batch x 1 x d
		#z = torch.mean(memory, dim=1, keepdim=True)

		# 跨维度注意力层
		batch_size, seq_length, d_model = memory.size()

        # 准备跨维度注意力层的输入
		key1 = self.pos_encoder(src2)
		#key1 = self.conditionalencoding(key1, src4)
		value1 = key1  # 假设键和值相同

		key2 = self.pos_encoder(src3)
		#key2 = self.conditionalencoding(key2, src4)
		value2 = key2  # 假设键和值相同

        # # 应用跨维度注意力层
		# cross_dim_output_1, cross_dim_output_2 = self.cross_dim_attention(memory, key1, value1, key2, value2)
        
		cross_dim_output_1 = self.encoder_layers02(memory, key1)
		cross_dim_output_2 = self.encoder_layers02(memory, key2)

		# 使用注意力分数作为权重
		attention_weights_1 = torch.softmax(cross_dim_output_1, dim=1)
		attention_weights_2 = torch.softmax(cross_dim_output_2, dim=1)
		#print("attention_weights_1:"+str(attention_weights_1.shape))

		# # 将注意力权重扩展到与memory相同的序列长度
		# attention_weights_1 = attention_weights_1.unsqueeze(2).expand(-1, -1, seq_length)
		# attention_weights_2 = attention_weights_2.unsqueeze(2).expand(-1, -1, seq_length)

		# 使用加权因子更新memory
		weighted_cross_dim_output_1 = (attention_weights_1 * cross_dim_output_1)
		weighted_cross_dim_output_2 = (attention_weights_2 * cross_dim_output_2)
		#print("weighted_cross_dim_output_1:"+str(weighted_cross_dim_output_1.shape))
		memory = memory + weighted_cross_dim_output_1 + weighted_cross_dim_output_2

        # 更新memory
		# memory = memory + cross_dim_output_1 + cross_dim_output_2  # 将跨维度注意力层的输出与原始memory合并
		# z = memory
		# z = torch.mean(memory, dim=1, keepdim=True)
		z = enhanced_multiscale_aggregation(memory)

		temp = abs(tgt[:,:,4] - tgt[:,:,5])# 加入56油箱之差绝对值
		tgt = torch.cat((tgt, temp.unsqueeze(2)), dim=2)
		# tgt = torch.cat((tgt, src4_one_hot), dim=2)
		tgt = self.linear_layer01(tgt)

		# tgt = torch.cat((tgt, src4_one_hot), dim=2)
		# tgt = self.linear_layer001(tgt)
		tgt = tgt * math.sqrt(model_dim)

		x = self.transformer_decoder(tgt, z)
		x = self.output_layer(x)
		x = self.fcn(x)
		return x

#更合理的引入架次信息
class TransformerBasicBottleneckScaling0502(nn.Module):
	def __init__(self, feats , num_flights1, max_len_per_flight1,num_flights2, max_len_per_flight2):
		super(TransformerBasicBottleneckScaling0502, self).__init__()
		self.name = 'TransformerBasicBottleneckScaling0502'
		self.lr = lr
		self.batch = 128
		self.n_feats = DIMS
		self.n_window = 50
		self.scale = 16
		self.maxflights = max(num_flights1 , num_flights2)
		self.linear_layer01 = nn.Linear(self.n_feats+1, self.n_feats*self.scale)
		self.linear_layer001 = nn.Linear(self.n_feats*self.scale + self.maxflights, self.n_feats*self.scale)
		self.linear_layer02 = nn.Linear(2, self.n_feats*self.scale) # 转速数据
		self.linear_layer03 = nn.Linear(3, self.n_feats*self.scale) # 过载数据
		self.output_layer = nn.Linear(self.n_feats*self.scale, self.n_feats)
		self.pos_encoder = PositionalEncoding(self.n_feats*self.scale, 0.1, self.n_window,batch_first=True)
		encoder_layers = TransformerEncoderLayer(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.encoder_layers02 = TransformerEncoderLayer02(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.transformer_encoder = TransformerEncoder(encoder_layers, 1)
		decoder_layers = TransformerDecoderLayer(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.transformer_decoder = TransformerDecoder(decoder_layers, 1)
		self.fcn = nn.Sigmoid()
		self.cross_dim_attention = CrossDimensionAttention(self.n_feats*self.scale, self.n_feats, dropout=0.1)  # 初始化跨维度注意力层
		self.condition_embedding_dim = 16
		self.conditionalencoding = ConditionalEncoding(self.maxflights, self.n_feats*self.scale, self.condition_embedding_dim)
	def forward(self, src1, src2, src3, src4, tgt): #src4代表架次信息
		model_dim = self.n_feats*self.scale
		src4 = src4[:,0,0].long().squeeze() # 架次信息 （batch_size,)
		# src4_one_hot = F.one_hot(src4, num_classes=6).float()

		# src4_one_hot = src4_one_hot.unsqueeze(1).expand(-1, src1.size(1), -1)
		temp = abs(src1[:,:,4] - src1[:,:,5])# 加入56油箱之差绝对值
		# print("temp:"+str(temp.shape))
		# print("src1:"+str(src1.shape))
		src1 = torch.cat((src1, temp.unsqueeze(2)), dim=2)
		
		src1 = self.linear_layer01(src1)

		# src1 = torch.cat((src1, src4_one_hot), dim=2)
		#src1 = self.linear_layer001(src1)
		src2 = self.linear_layer02(src2)
		src3 = self.linear_layer03(src3)

		src1 = src1 * math.sqrt(model_dim)
		src2 = src2 * math.sqrt(model_dim)
		src3 = src3 * math.sqrt(model_dim)

		src1 = self.pos_encoder(src1)
		src1 = self.conditionalencoding(src1, src4)
		# batch x t x d
		memory = self.transformer_encoder(src1)
		# batch x 1 x d
		#z = torch.mean(memory, dim=1, keepdim=True)

		# 跨维度注意力层
		batch_size, seq_length, d_model = memory.size()

        # 准备跨维度注意力层的输入
		key1 = self.pos_encoder(src2)
		#key1 = self.conditionalencoding(key1, src4)
		value1 = key1  # 假设键和值相同

		key2 = self.pos_encoder(src3)
		#key2 = self.conditionalencoding(key2, src4)
		value2 = key2  # 假设键和值相同

        # # 应用跨维度注意力层
		# cross_dim_output_1, cross_dim_output_2 = self.cross_dim_attention(memory, key1, value1, key2, value2)
        
		cross_dim_output_1 = self.encoder_layers02(memory, key1)
		cross_dim_output_2 = self.encoder_layers02(memory, key2)

		# 使用注意力分数作为权重
		attention_weights_1 = torch.softmax(cross_dim_output_1, dim=1)
		attention_weights_2 = torch.softmax(cross_dim_output_2, dim=1)
		#print("attention_weights_1:"+str(attention_weights_1.shape))

		# # 将注意力权重扩展到与memory相同的序列长度
		# attention_weights_1 = attention_weights_1.unsqueeze(2).expand(-1, -1, seq_length)
		# attention_weights_2 = attention_weights_2.unsqueeze(2).expand(-1, -1, seq_length)

		# 使用加权因子更新memory
		weighted_cross_dim_output_1 = (attention_weights_1 * cross_dim_output_1)
		weighted_cross_dim_output_2 = (attention_weights_2 * cross_dim_output_2)
		#print("weighted_cross_dim_output_1:"+str(weighted_cross_dim_output_1.shape))
		memory = memory + weighted_cross_dim_output_1 + weighted_cross_dim_output_2

        # 更新memory
		# memory = memory + cross_dim_output_1 + cross_dim_output_2  # 将跨维度注意力层的输出与原始memory合并
		# z = memory
		# z = torch.mean(memory, dim=1, keepdim=True)
		z = enhanced_multiscale_aggregation(memory)

		temp = abs(tgt[:,:,4] - tgt[:,:,5])# 加入56油箱之差绝对值
		tgt = torch.cat((tgt, temp.unsqueeze(2)), dim=2)
		# tgt = torch.cat((tgt, src4_one_hot), dim=2)
		tgt = self.linear_layer01(tgt)

		# tgt = torch.cat((tgt, src4_one_hot), dim=2)
		# tgt = self.linear_layer001(tgt)
		tgt = tgt * math.sqrt(model_dim)

		x = self.transformer_decoder(tgt, z)
		x = self.output_layer(x)
		x = self.fcn(x)
		return x
	

import torch.nn.init as init

#全局信息引入
class TransformerBasicBottleneckScaling0504(nn.Module):
    def __init__(self, feats, num_flights1, max_len_per_flight1, num_flights2, max_len_per_flight2):
        super(TransformerBasicBottleneckScaling0504, self).__init__()
        self.name = 'TransformerBasicBottleneckScaling0504'
        self.lr = lr
        self.batch = 128
        self.n_feats = 6
        self.n_window = 50
        self.scale = 16
        self.maxflights = max(num_flights1, num_flights2)
        self.linear_layer01 = nn.Linear(self.n_feats + 1, self.n_feats * self.scale)
        self.linear_layer001 = nn.Linear(self.n_feats * self.scale + self.maxflights, self.n_feats * self.scale)
        self.linear_layer02 = nn.Linear(2, self.n_feats * self.scale)  # 转速数据
        self.linear_layer03 = nn.Linear(3, self.n_feats * self.scale)  # 过载数据
        self.global_trend_layer = nn.Linear(self.n_feats, self.n_feats * self.scale)  # 全局趋势数据
        self.output_layer = nn.Linear(self.n_feats * self.scale, self.n_feats)
        self.pos_encoder = PositionalEncoding(self.n_feats * self.scale, 0.1, self.n_window, batch_first=True)
        encoder_layers = TransformerEncoderLayer(d_model=self.n_feats * self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1, batch_first=True)
        self.encoder_layers02 = TransformerEncoderLayer(d_model=self.n_feats * self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1, batch_first=True)
        self.transformer_encoder = TransformerEncoder(encoder_layers, 1)
        decoder_layers = TransformerDecoderLayer(d_model=self.n_feats * self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1, batch_first=True)
        self.transformer_decoder = TransformerDecoder(decoder_layers, 1)
        self.fcn = nn.Sigmoid()
        self.cross_dim_attention = CrossDimensionAttention(self.n_feats * self.scale, self.n_feats, dropout=0.1)  # 初始化跨维度注意力层
        self.condition_embedding_dim = 16
        self.conditionalencoding = ConditionalEncoding(self.maxflights, self.n_feats * self.scale, self.condition_embedding_dim)
        self.a = nn.Parameter(torch.tensor(0.1))  # 初始化可训练系数a
        init.uniform_(self.a, 0, 1)  # 将a限制在[0.1, 10.0]的范围内
    def forward(self, src1, src2, src3, src4, src5, tgt):
        model_dim = self.n_feats * self.scale
        src4 = src4[:,0,0].long().squeeze()  # 架次信息 （batch_size,)


        temp = abs(src1[:,:,4] - src1[:,:,5])  # 加入56油箱之差绝对值

        src1 = (1-self.a)*src1+self.a*src5
        src1 = torch.cat((src1, temp.unsqueeze(2)), dim=2)
        # print(f"src1 shape: {src1.shape}")
        # print(f"self.linear_layer01 weight shape: {self.linear_layer01.weight.shape}")
        # print(f"feats: {self.n_feats}")
        src1 = self.linear_layer01(src1)
        src2 = self.linear_layer02(src2)
        src3 = self.linear_layer03(src3)

        # 融合全局趋势信息
        src5 = self.global_trend_layer(src5)

        # 多头注意力机制融合局部信息和全局信息
        src1 = src1 * math.sqrt(model_dim)
        src2 = src2 * math.sqrt(model_dim)
        src3 = src3 * math.sqrt(model_dim)
        src5 = src5 * math.sqrt(model_dim)

        src1 = self.pos_encoder(src1)
        src1 = self.conditionalencoding(src1, src4)
        memory = self.transformer_encoder(src1)

        # 跨维度注意力层
        batch_size, seq_length, d_model = memory.size()
        key1 = self.pos_encoder(src2)
        value1 = key1
        key2 = self.pos_encoder(src3)
        value2 = key2

        cross_dim_output_1 = self.encoder_layers02(memory, key1)
        cross_dim_output_2 = self.encoder_layers02(memory, key2)

        attention_weights_1 = torch.softmax(cross_dim_output_1, dim=1)
        attention_weights_2 = torch.softmax(cross_dim_output_2, dim=1)
        weighted_cross_dim_output_1 = (attention_weights_1 * cross_dim_output_1)
        weighted_cross_dim_output_2 = (attention_weights_2 * cross_dim_output_2)
        memory = memory + weighted_cross_dim_output_1 + weighted_cross_dim_output_2

        # 融合全局趋势信息到 memory
        memory = memory + src5
        # memory = (1- self.a)*memory + self.a * src5  # 用可训练系数 a 调整全局趋势信息的权重

        # 解码器部分
        z = enhanced_multiscale_aggregation(memory)
        temp = abs(tgt[:,:,4] - tgt[:,:,5])
        tgt = torch.cat((tgt, temp.unsqueeze(2)), dim=2)
        tgt = self.linear_layer01(tgt)
        tgt = tgt * math.sqrt(model_dim)

        x = self.transformer_decoder(tgt, z)
        x = self.output_layer(x)
        x = self.fcn(x)
        return x

class TransformerBasicBottleneckScaling0504_NoEmbedding(nn.Module):
    def __init__(self, feats, num_flights1, max_len_per_flight1, num_flights2, max_len_per_flight2):
        super(TransformerBasicBottleneckScaling0504_NoEmbedding, self).__init__()
        self.name = 'TransformerBasicBottleneckScaling0504_NoEmbedding'
        self.lr = lr
        self.batch = 128
        self.n_feats = 6
        self.n_window = 50
        self.scale = 16
        self.maxflights = max(num_flights1, num_flights2)
        self.linear_layer01 = nn.Linear(self.n_feats + 1, self.n_feats * self.scale)
        self.linear_layer001 = nn.Linear(self.n_feats * self.scale + self.maxflights, self.n_feats * self.scale)
        self.global_trend_layer = nn.Linear(self.n_feats, self.n_feats * self.scale)  # 全局趋势数据
        self.output_layer = nn.Linear(self.n_feats * self.scale, self.n_feats)
        self.pos_encoder = PositionalEncoding(self.n_feats * self.scale, 0.1, self.n_window, batch_first=True)
        encoder_layers = TransformerEncoderLayer(d_model=self.n_feats * self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1, batch_first=True)
        self.transformer_encoder = TransformerEncoder(encoder_layers, 1)
        decoder_layers = TransformerDecoderLayer(d_model=self.n_feats * self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1, batch_first=True)
        self.transformer_decoder = TransformerDecoder(decoder_layers, 1)
        self.fcn = nn.Sigmoid()
        self.cross_dim_attention = CrossDimensionAttention(self.n_feats * self.scale, self.n_feats, dropout=0.1)  # 初始化跨维度注意力层
        self.condition_embedding_dim = 16
        self.conditionalencoding = ConditionalEncoding(self.maxflights, self.n_feats * self.scale, self.condition_embedding_dim)
        self.a = nn.Parameter(torch.tensor(0.1))  # 初始化可训练系数a
        init.uniform_(self.a, 0, 1)  # 将a限制在[0.1, 10.0]的范围内

    def forward(self, src1, src2, src3, src4, src5, tgt):
        model_dim = self.n_feats * self.scale
        src4 = src4[:,0,0].long().squeeze()  # 架次信息 （batch_size,)

        temp = abs(src1[:,:,4] - src1[:,:,5])  # 加入56油箱之差绝对值

        src1 = (1 - self.a) * src1 + self.a * src5
        src1 = torch.cat((src1, temp.unsqueeze(2)), dim=2)
        src1 = self.linear_layer01(src1)

        # 融合全局趋势信息
        src5 = self.global_trend_layer(src5)

        # 多头注意力机制融合局部信息和全局信息
        src1 = src1 * math.sqrt(model_dim)
        src5 = src5 * math.sqrt(model_dim)

        src1 = self.pos_encoder(src1)
        src1 = self.conditionalencoding(src1, src4)
        memory = self.transformer_encoder(src1)

        # 跨维度注意力层
        batch_size, seq_length, d_model = memory.size()

        # 融合全局趋势信息到 memory
        memory = memory + src5

        # 解码器部分
        z = memory.mean(dim=1, keepdim=True)  # 均值压缩
        temp = abs(tgt[:,:,4] - tgt[:,:,5])
        tgt = torch.cat((tgt, temp.unsqueeze(2)), dim=2)
        tgt = self.linear_layer01(tgt)
        tgt = tgt * math.sqrt(model_dim)

        x = self.transformer_decoder(tgt, z)
        x = self.output_layer(x)
        x = self.fcn(x)
        return x



class TransformerBasicBottleneckScaling0504_Noglobal(nn.Module):
    def __init__(self, feats, num_flights1, max_len_per_flight1, num_flights2, max_len_per_flight2):
        super(TransformerBasicBottleneckScaling0504_Noglobal, self).__init__()
        self.name = 'TransformerBasicBottleneckScaling0504_Noglobal'
        self.lr = lr
        self.batch = 128
        self.n_feats = 6
        self.n_window = 50
        self.scale = 16
        self.maxflights = max(num_flights1, num_flights2)
        self.linear_layer01 = nn.Linear(self.n_feats + 1, self.n_feats * self.scale)
        self.linear_layer001 = nn.Linear(self.n_feats * self.scale + self.maxflights, self.n_feats * self.scale)
        self.linear_layer02 = nn.Linear(2, self.n_feats * self.scale)  # 转速数据
        self.linear_layer03 = nn.Linear(3, self.n_feats * self.scale)  # 过载数据
        self.output_layer = nn.Linear(self.n_feats * self.scale, self.n_feats)
        self.pos_encoder = PositionalEncoding(self.n_feats * self.scale, 0.1, self.n_window, batch_first=True)
        encoder_layers = TransformerEncoderLayer(d_model=self.n_feats * self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1, batch_first=True)
        self.encoder_layers02 = TransformerEncoderLayer(d_model=self.n_feats * self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1, batch_first=True)
        self.transformer_encoder = TransformerEncoder(encoder_layers, 1)
        decoder_layers = TransformerDecoderLayer(d_model=self.n_feats * self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1, batch_first=True)
        self.transformer_decoder = TransformerDecoder(decoder_layers, 1)
        self.fcn = nn.Sigmoid()
        self.cross_dim_attention = CrossDimensionAttention(self.n_feats * self.scale, self.n_feats, dropout=0.1)  # 初始化跨维度注意力层
        self.condition_embedding_dim = 16
        self.conditionalencoding = ConditionalEncoding(self.maxflights, self.n_feats * self.scale, self.condition_embedding_dim)
        self.a = nn.Parameter(torch.tensor(0.1))  # 初始化可训练系数a
        init.uniform_(self.a, 0, 1)  # 将a限制在[0.1, 10.0]的范围内

    def forward(self, src1, src2, src3, src4, src5, tgt):
        model_dim = self.n_feats * self.scale
        src4 = src4[:, 0, 0].long().squeeze()  # 架次信息 （batch_size,)

        temp = abs(src1[:, :, 4] - src1[:, :, 5])  # 加入56油箱之差绝对值

        src1 = (1 - self.a) * src1 + self.a * src5
        src1 = torch.cat((src1, temp.unsqueeze(2)), dim=2)
        src1 = self.linear_layer01(src1)
        src2 = self.linear_layer02(src2)
        src3 = self.linear_layer03(src3)

        # 多头注意力机制融合局部信息
        src1 = src1 * math.sqrt(model_dim)
        src2 = src2 * math.sqrt(model_dim)
        src3 = src3 * math.sqrt(model_dim)

        src1 = self.pos_encoder(src1)
        src1 = self.conditionalencoding(src1, src4)
        memory = self.transformer_encoder(src1)

        # 跨维度注意力层
        batch_size, seq_length, d_model = memory.size()
        key1 = self.pos_encoder(src2)
        value1 = key1
        key2 = self.pos_encoder(src3)
        value2 = key2

        cross_dim_output_1 = self.encoder_layers02(memory, key1)
        cross_dim_output_2 = self.encoder_layers02(memory, key2)

        attention_weights_1 = torch.softmax(cross_dim_output_1, dim=1)
        attention_weights_2 = torch.softmax(cross_dim_output_2, dim=1)
        weighted_cross_dim_output_1 = attention_weights_1 * cross_dim_output_1
        weighted_cross_dim_output_2 = attention_weights_2 * cross_dim_output_2
        memory = memory + weighted_cross_dim_output_1 + weighted_cross_dim_output_2

        # 解码器部分
        z = memory.mean(dim=1, keepdim=True)  # 均值压缩
        temp = abs(tgt[:, :, 4] - tgt[:, :, 5])
        tgt = torch.cat((tgt, temp.unsqueeze(2)), dim=2)
        tgt = self.linear_layer01(tgt)
        tgt = tgt * math.sqrt(model_dim)

        x = self.transformer_decoder(tgt, z)
        x = self.output_layer(x)
        x = self.fcn(x)
        return x



class TransformerBasicBottleneckScaling0504_Nomutiwindow(nn.Module):
    def __init__(self, feats, num_flights1, max_len_per_flight1, num_flights2, max_len_per_flight2):
        super(TransformerBasicBottleneckScaling0504_Nomutiwindow, self).__init__()
        self.name = 'TransformerBasicBottleneckScaling0504_Nomutiwindow'
        self.lr = lr
        self.batch = 128
        self.n_feats = 6
        self.n_window = 50
        self.scale = 16
        self.maxflights = max(num_flights1, num_flights2)
        self.linear_layer01 = nn.Linear(self.n_feats + 1, self.n_feats * self.scale)
        self.linear_layer001 = nn.Linear(self.n_feats * self.scale + self.maxflights, self.n_feats * self.scale)
        self.linear_layer02 = nn.Linear(2, self.n_feats * self.scale)  # 转速数据
        self.linear_layer03 = nn.Linear(3, self.n_feats * self.scale)  # 过载数据
        self.global_trend_layer = nn.Linear(self.n_feats, self.n_feats * self.scale)  # 全局趋势数据
        self.output_layer = nn.Linear(self.n_feats * self.scale, self.n_feats)
        self.pos_encoder = PositionalEncoding(self.n_feats * self.scale, 0.1, self.n_window, batch_first=True)
        encoder_layers = TransformerEncoderLayer(d_model=self.n_feats * self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1, batch_first=True)
        self.encoder_layers02 = TransformerEncoderLayer(d_model=self.n_feats * self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1, batch_first=True)
        self.transformer_encoder = TransformerEncoder(encoder_layers, 1)
        decoder_layers = TransformerDecoderLayer(d_model=self.n_feats * self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1, batch_first=True)
        self.transformer_decoder = TransformerDecoder(decoder_layers, 1)
        self.fcn = nn.Sigmoid()
        self.cross_dim_attention = CrossDimensionAttention(self.n_feats * self.scale, self.n_feats, dropout=0.1)  # 初始化跨维度注意力层
        self.condition_embedding_dim = 16
        self.conditionalencoding = ConditionalEncoding(self.maxflights, self.n_feats * self.scale, self.condition_embedding_dim)
        self.a = nn.Parameter(torch.tensor(0.1))  # 初始化可训练系数a
        init.uniform_(self.a, 0, 1)  # 将a限制在[0.1, 10.0]的范围内
    
    def forward(self, src1, src2, src3, src4, src5, tgt):
        model_dim = self.n_feats * self.scale
        src4 = src4[:,0,0].long().squeeze()  # 架次信息 （batch_size,)

        temp = abs(src1[:,:,4] - src1[:,:,5])  # 加入56油箱之差绝对值

        src1 = (1-self.a)*src1+self.a*src5
        src1 = torch.cat((src1, temp.unsqueeze(2)), dim=2)
        src1 = self.linear_layer01(src1)
        src2 = self.linear_layer02(src2)
        src3 = self.linear_layer03(src3)

        # 融合全局趋势信息
        src5 = self.global_trend_layer(src5)

        # 多头注意力机制融合局部信息和全局信息
        src1 = src1 * math.sqrt(model_dim)
        src2 = src2 * math.sqrt(model_dim)
        src3 = src3 * math.sqrt(model_dim)
        src5 = src5 * math.sqrt(model_dim)

        src1 = self.pos_encoder(src1)
        src1 = self.conditionalencoding(src1, src4)
        memory = self.transformer_encoder(src1)

        # 跨维度注意力层
        batch_size, seq_length, d_model = memory.size()
        key1 = self.pos_encoder(src2)
        value1 = key1
        key2 = self.pos_encoder(src3)
        value2 = key2

        cross_dim_output_1 = self.encoder_layers02(memory, key1)
        cross_dim_output_2 = self.encoder_layers02(memory, key2)

        attention_weights_1 = torch.softmax(cross_dim_output_1, dim=1)
        attention_weights_2 = torch.softmax(cross_dim_output_2, dim=1)
        weighted_cross_dim_output_1 = (attention_weights_1 * cross_dim_output_1)
        weighted_cross_dim_output_2 = (attention_weights_2 * cross_dim_output_2)
        memory = memory + weighted_cross_dim_output_1 + weighted_cross_dim_output_2

        # 融合全局趋势信息到 memory
        memory = memory + src5

        # 简单均值压缩
        z = torch.mean(memory, dim=1, keepdim=True)

        temp = abs(tgt[:,:,4] - tgt[:,:,5])
        tgt = torch.cat((tgt, temp.unsqueeze(2)), dim=2)
        tgt = self.linear_layer01(tgt)
        tgt = tgt * math.sqrt(model_dim)

        x = self.transformer_decoder(tgt, z)
        x = self.output_layer(x)
        x = self.fcn(x)
        return x

class TransformerBasicBottleneckScaling0504_Nocondition(nn.Module):
    def __init__(self, feats, num_flights1, max_len_per_flight1, num_flights2, max_len_per_flight2):
        super(TransformerBasicBottleneckScaling0504_Nocondition, self).__init__()
        self.name = 'TransformerBasicBottleneckScaling0504_Nocondition'
        self.lr = lr
        self.batch = 128
        self.n_feats = 6
        self.n_window = 50
        self.scale = 16
        self.maxflights = max(num_flights1, num_flights2)
        self.linear_layer01 = nn.Linear(self.n_feats + 1, self.n_feats * self.scale)
        self.linear_layer001 = nn.Linear(self.n_feats * self.scale + self.maxflights, self.n_feats * self.scale)
        self.linear_layer02 = nn.Linear(2, self.n_feats * self.scale)  # 转速数据
        self.linear_layer03 = nn.Linear(3, self.n_feats * self.scale)  # 过载数据
        self.global_trend_layer = nn.Linear(self.n_feats, self.n_feats * self.scale)  # 全局趋势数据
        self.output_layer = nn.Linear(self.n_feats * self.scale, self.n_feats)
        self.pos_encoder = PositionalEncoding(self.n_feats * self.scale, 0.1, self.n_window, batch_first=True)
        encoder_layers = TransformerEncoderLayer(d_model=self.n_feats * self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1, batch_first=True)
        self.encoder_layers02 = TransformerEncoderLayer(d_model=self.n_feats * self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1, batch_first=True)
        self.transformer_encoder = TransformerEncoder(encoder_layers, 1)
        decoder_layers = TransformerDecoderLayer(d_model=self.n_feats * self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1, batch_first=True)
        self.transformer_decoder = TransformerDecoder(decoder_layers, 1)
        self.fcn = nn.Sigmoid()
        self.cross_dim_attention = CrossDimensionAttention(self.n_feats * self.scale, self.n_feats, dropout=0.1)  # 初始化跨维度注意力层
        self.a = nn.Parameter(torch.tensor(0.1))  # 初始化可训练系数a
        init.uniform_(self.a, 0, 1)  # 将a限制在[0.1, 10.0]的范围内
    def forward(self, src1, src2, src3, src4, src5, tgt):
        model_dim = self.n_feats * self.scale
        src4 = src4[:,0,0].long().squeeze()  # 架次信息 （batch_size,)


        temp = abs(src1[:,:,4] - src1[:,:,5])  # 加入56油箱之差绝对值

        src1 = (1-self.a)*src1+self.a*src5
        src1 = torch.cat((src1, temp.unsqueeze(2)), dim=2)
        src1 = self.linear_layer01(src1)
        src2 = self.linear_layer02(src2)
        src3 = self.linear_layer03(src3)

        # 融合全局趋势信息
        src5 = self.global_trend_layer(src5)

        # 多头注意力机制融合局部信息和全局信息
        src1 = src1 * math.sqrt(model_dim)
        src2 = src2 * math.sqrt(model_dim)
        src3 = src3 * math.sqrt(model_dim)
        src5 = src5 * math.sqrt(model_dim)

        src1 = self.pos_encoder(src1)
        memory = self.transformer_encoder(src1)

        # 跨维度注意力层
        batch_size, seq_length, d_model = memory.size()
        key1 = self.pos_encoder(src2)
        value1 = key1
        key2 = self.pos_encoder(src3)
        value2 = key2

        cross_dim_output_1 = self.encoder_layers02(memory, key1)
        cross_dim_output_2 = self.encoder_layers02(memory, key2)

        attention_weights_1 = torch.softmax(cross_dim_output_1, dim=1)
        attention_weights_2 = torch.softmax(cross_dim_output_2, dim=1)
        weighted_cross_dim_output_1 = (attention_weights_1 * cross_dim_output_1)
        weighted_cross_dim_output_2 = (attention_weights_2 * cross_dim_output_2)
        memory = memory + weighted_cross_dim_output_1 + weighted_cross_dim_output_2

        # 融合全局趋势信息到 memory
        memory = memory + src5

        # 解码器部分
        z = enhanced_multiscale_aggregation(memory)
        temp = abs(tgt[:,:,4] - tgt[:,:,5])
        tgt = torch.cat((tgt, temp.unsqueeze(2)), dim=2)
        tgt = self.linear_layer01(tgt)
        tgt = tgt * math.sqrt(model_dim)

        x = self.transformer_decoder(tgt, z)
        x = self.output_layer(x)
        x = self.fcn(x)
        return x



# 尝试引入转置？
class TransformerBasicBottleneckScaling0503(nn.Module):
	def __init__(self, feats , num_flights1, max_len_per_flight1,num_flights2, max_len_per_flight2):
		super(TransformerBasicBottleneckScaling0503, self).__init__()
		self.name = 'TransformerBasicBottleneckScaling0503'
		self.lr = lr
		self.batch = 128
		self.n_feats = DIMS
		self.n_window = 50
		self.scale = 16
		self.maxflights = max(num_flights1 , num_flights2)
		self.linear_layer01 = nn.Linear(self.n_feats+1, self.n_feats*self.scale)
		self.linear_layer001 = nn.Linear(self.n_feats*self.scale + self.maxflights, self.n_feats*self.scale)
		self.linear_layer02 = nn.Linear(2, self.n_feats*self.scale) # 转速数据
		self.linear_layer03 = nn.Linear(3, self.n_feats*self.scale) # 过载数据
		self.output_layer = nn.Linear(self.n_feats*self.scale, self.n_feats)
		self.pos_encoder = PositionalEncoding(self.n_feats*self.scale, 0.1, self.n_window,batch_first=True)
		encoder_layers = TransformerEncoderLayer(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		encoder_layers_T = TransformerEncoderLayer(d_model=self.n_window, nhead=5, dim_feedforward=256, dropout=0.1,batch_first=True)

		self.encoder_layers02 = TransformerEncoderLayer02(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		self.transformer_encoder = TransformerEncoder(encoder_layers, 1)
		self.transformer_encoder_T = TransformerEncoder(encoder_layers_T, 1)
		decoder_layers = TransformerDecoderLayer(d_model=self.n_feats*self.scale, nhead=self.n_feats, dim_feedforward=256, dropout=0.1,batch_first=True)
		decoder_layers_T = TransformerDecoderLayer(d_model=self.n_window, nhead=5, dim_feedforward=256, dropout=0.1,batch_first=True)

		self.transformer_decoder = TransformerDecoder(decoder_layers, 1)
		self.transformer_decoder_T = TransformerDecoder(decoder_layers_T, 1)
		self.fcn = nn.Sigmoid()
		self.cross_dim_attention = CrossDimensionAttention(self.n_feats*self.scale, self.n_feats, dropout=0.1)  # 初始化跨维度注意力层
		self.condition_embedding_dim = 16
		self.conditionalencoding = ConditionalEncoding(self.maxflights, self.n_feats*self.scale, self.condition_embedding_dim)
	def forward(self, src1, src2, src3, src4, tgt): #src4代表架次信息
		model_dim = self.n_feats*self.scale
		src4 = src4[:,0,0].long().squeeze() # 架次信息 （batch_size,)
		# src4_one_hot = F.one_hot(src4, num_classes=6).float()
		src1_T = src1.permute(0, 2, 1)
		# src4_one_hot = src4_one_hot.unsqueeze(1).expand(-1, src1.size(1), -1)
		temp = abs(src1[:,:,4] - src1[:,:,5])# 加入56油箱之差绝对值
		# print("temp:"+str(temp.shape))
		# print("src1:"+str(src1.shape))
		src1 = torch.cat((src1, temp.unsqueeze(2)), dim=2)
		
		src1 = self.linear_layer01(src1)

		# src1 = torch.cat((src1, src4_one_hot), dim=2)
		#src1 = self.linear_layer001(src1)
		src2 = self.linear_layer02(src2)
		src3 = self.linear_layer03(src3)

		src1 = src1 * math.sqrt(model_dim)
		src2 = src2 * math.sqrt(model_dim)
		src3 = src3 * math.sqrt(model_dim)

		src1 = self.pos_encoder(src1)
		src1 = self.conditionalencoding(src1, src4)
		# batch x t x d
		memory = self.transformer_encoder(src1)
		memory_T = self.transformer_encoder_T(src1_T)
		# batch x 1 x d
		#z = torch.mean(memory, dim=1, keepdim=True)

		# 跨维度注意力层
		batch_size, seq_length, d_model = memory.size()

        # 准备跨维度注意力层的输入
		key1 = self.pos_encoder(src2)
		#key1 = self.conditionalencoding(key1, src4)
		value1 = key1  # 假设键和值相同

		key2 = self.pos_encoder(src3)
		#key2 = self.conditionalencoding(key2, src4)
		value2 = key2  # 假设键和值相同

        # # 应用跨维度注意力层
		# cross_dim_output_1, cross_dim_output_2 = self.cross_dim_attention(memory, key1, value1, key2, value2)
        
		cross_dim_output_1 = self.encoder_layers02(memory, key1)
		cross_dim_output_2 = self.encoder_layers02(memory, key2)

		# 使用注意力分数作为权重
		attention_weights_1 = torch.softmax(cross_dim_output_1, dim=1)
		attention_weights_2 = torch.softmax(cross_dim_output_2, dim=1)
		#print("attention_weights_1:"+str(attention_weights_1.shape))

		# # 将注意力权重扩展到与memory相同的序列长度
		# attention_weights_1 = attention_weights_1.unsqueeze(2).expand(-1, -1, seq_length)
		# attention_weights_2 = attention_weights_2.unsqueeze(2).expand(-1, -1, seq_length)

		# 使用加权因子更新memory
		weighted_cross_dim_output_1 = (attention_weights_1 * cross_dim_output_1)
		weighted_cross_dim_output_2 = (attention_weights_2 * cross_dim_output_2)
		#print("weighted_cross_dim_output_1:"+str(weighted_cross_dim_output_1.shape))
		memory = memory + weighted_cross_dim_output_1 + weighted_cross_dim_output_2

        # 更新memory
		# memory = memory + cross_dim_output_1 + cross_dim_output_2  # 将跨维度注意力层的输出与原始memory合并
		# z = memory
		# z = torch.mean(memory, dim=1, keepdim=True)
		z = enhanced_multiscale_aggregation(memory)

		tgt_T = tgt.permute(0, 2, 1)
		temp = abs(tgt[:,:,4] - tgt[:,:,5])# 加入56油箱之差绝对值
		tgt = torch.cat((tgt, temp.unsqueeze(2)), dim=2)
		# tgt = torch.cat((tgt, src4_one_hot), dim=2)
		tgt = self.linear_layer01(tgt)

		# tgt = torch.cat((tgt, src4_one_hot), dim=2)
		# tgt = self.linear_layer001(tgt)
		tgt = tgt * math.sqrt(model_dim)

		x = self.transformer_decoder(tgt, z)
		x_T = self.transformer_decoder_T(tgt_T, memory_T)
		x = self.output_layer(x)
		x = self.fcn(x_T.permute(0, 2, 1))

		return x





class EnhancedTransformerBasicBottleneckScaling(nn.Module):
    def __init__(self, feats):
        super(EnhancedTransformerBasicBottleneckScaling, self).__init__()
        self.name = 'EnhancedTransformerBasicBottleneckScaling'
        self.lr = lr
        self.batch = 128
        self.n_feats = feats
        self.n_window = 50
        self.scale = 16  # Increase the scale for more complex models
        self.linear_layer = nn.Linear(feats, self.scale*feats)
        self.output_layer = nn.Linear(self.scale*feats, feats)
        # Use a learnable positional encoding for better generalization
        self.pos_encoder = PositionalEncoding(self.scale*feats, 0.1, self.n_window)
        # Increase the number of layers and heads for stronger学习能力
        encoder_layers = TransformerEncoderLayer(d_model=feats*self.scale, nhead=feats, dim_feedforward=256, dropout=0.1)
        self.transformer_encoder = TransformerEncoder(encoder_layers, num_layers=3)  # Increase the number of layers
        decoder_layers = TransformerDecoderLayer(d_model=feats*self.scale, nhead=feats, dim_feedforward=256, dropout=0.1)
        self.transformer_decoder = TransformerDecoder(decoder_layers, num_layers=3)  # Increase the number of layers
        self.fcn = nn.Sigmoid()
        # Add a residual connection after the encoder
        self.encoder_residual = nn.Sequential(
            nn.Linear(self.scale*feats, self.scale*feats),
            nn.ReLU()
        )
        # Add a residual connection after the decoder
        self.decoder_residual = nn.Sequential(
            nn.Linear(self.scale*feats, self.scale*feats),
            nn.ReLU()
        )

    def forward(self, src, tgt):
        model_dim = self.scale * self.n_feats

        src = self.linear_layer(src)
        src = src * math.sqrt(model_dim)
        src = self.pos_encoder(src)
        memory = self.transformer_encoder(src) 
        z = torch.mean(memory, dim=1, keepdim=True)

        tgt = self.linear_layer(tgt)
        tgt = tgt * math.sqrt(model_dim)
        tgt = self.pos_encoder(tgt)

        # Add residual connection after the encoder
        tgt = tgt + self.encoder_residual(memory)

        x = self.transformer_decoder(tgt, z)
        # Add residual connection after the decoder
        x = x + self.decoder_residual(x)

        x = self.output_layer(x)
        x = self.fcn(x)
        return x