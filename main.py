import pickle
import os
import pandas as pd
from tqdm import tqdm
from src.models import *
from src.constants import *
from src.plotting import *
from src.pot import *
from src.utils import *
from src.diagnosis import *
from src.merlin import *
from torch.utils.data import Dataset, DataLoader, TensorDataset
import torch.nn as nn
import torch
from time import time
from pprint import pprint
# from beepy import beep

skip = 0  # 初始化外部计数器
sum = 0 # 加入架次信息
# def convert_to_windows(data,n_window, dataset):
# 	skip = 0
# 	sum = 0
# 	tmp = 0
# 	flight_len = []
# 	windows = []; w_size = n_window
# 	for i, g in enumerate(data): 
# 		if skip > 0:
#         # 如果 skip 大于0，减少计数器并跳过当前迭代
# 			skip -= 1
# 			continue
# 		# print(w_size)
# 		if i >= w_size: w = data[i-w_size:i]
# 		# else: w = torch.cat([data[0].repeat(w_size-i, 1), data[0:i]])
# 		else: w = data[0:w_size]
# 		if ("YL" in dataset):
# 			#print(w.shape)
# 			if abs(w[w_size-1][0]-w[w_size-2][0])>0.15:
# 				print(i)
# 				flight_len.append(i-tmp)
# 				tmp=i
# 				        # 快进 w_size 步
# 				sum += 1
# 				skip = w_size
# 				continue  # 继续下一次循环迭代

# 		# 添加架次信息到时间窗中
# 		flight_info = torch.tensor([[sum]] * w_size)  # 将 sum 转换为形状为 (50, 1) 的张量
# 		if('TransformerBasicBottleneckScaling' in args.model):
# 			w = torch.cat((w, flight_info), dim=1)
# 		windows.append(w if 'TranAD' in args.model or 'Attention' in args.model or 'TransformerBasicBottleneckScaling' in args.model else w.view(-1))
# 	# print(len(windows))
# 	return torch.stack(windows), sum, flight_len



def calculate_global_trend(data, window_size):
    """
    计算全局趋势，使用滑动平均方法
    """
    trend = torch.zeros_like(data)
    for i in range(len(data)):
        if i < window_size:
            trend[i] = torch.mean(data[:i+1], dim=0)
        else:
            trend[i] = torch.mean(data[i-window_size+1:i+1], dim=0)
    return trend

def calculate_trends_by_flights(data, flight_boundaries, window_size):
    """
    根据架次边界计算每个架次的全局趋势
    """
    trends = torch.zeros_like(data)
    start = 0
    for end in flight_boundaries:
        trends[start:end] = calculate_global_trend(data[start:end], window_size)
        start = end
    return trends

def convert_to_windows(data, n_window, dataset, model_name,th):
    skip = 0
    sum_flights = 0
    tmp = 0
    flight_len = []
    windows = []
    w_size = n_window
    flight_boundaries = []

    # 标识每个架次的边界
    for i, g in enumerate(data):
        if i >= w_size and abs(data[i][0] - data[i-1][0]) > th:
            flight_boundaries.append(i)
    
    flight_boundaries.append(len(data))  # 加入最后一段的边界

    # 计算多个窗口大小的全局趋势
    #global_trend_500 = calculate_trends_by_flights(data, flight_boundaries, n_window*10)
    global_trend_5000 = calculate_trends_by_flights(data, flight_boundaries, n_window*100)

    for i, g in enumerate(data): 
        if skip > 0:
            skip -= 1
            continue
        if i >= w_size: 
            w = data[i-w_size:i]
            #trend_500 = global_trend_500[i-w_size:i]  # 对应时间窗口的500窗口全局趋势
            trend_5000 = global_trend_5000[i-w_size:i]  # 对应时间窗口的5000窗口全局趋势
        else: 
            w = data[0:w_size]
            #trend_500 = global_trend_500[0:w_size]  # 对应时间窗口的500窗口全局趋势
            trend_5000 = global_trend_5000[0:w_size]  # 对应时间窗口的5000窗口全局趋势
            
        if "YL" in dataset:
            if abs(w[w_size-1][0] - w[w_size-2][0]) > th:
                flight_len.append(i - tmp)
                tmp = i
                sum_flights += 1
                skip = w_size
                continue

        # 添加架次信息到时间窗中
        flight_info = torch.tensor([[sum_flights]] * w_size)  # 将 sum_flights 转换为形状为 (50, 1) 的张量
        if 'TransformerBasicBottleneckScaling' in model_name:
            w = torch.cat((w, flight_info), dim=1)

        # 添加全局趋势到时间窗中
        if 'TransformerBasicBottleneckScaling' in model_name:
            #w = torch.cat((w, trend_500[:,0:6]), dim=1)
            w = torch.cat((w, trend_5000[:,0:6]), dim=1)

        windows.append(w if 'TranAD' in model_name or 'Attention' in model_name or 'TransformerBasicBottleneckScaling' in model_name else w) #else w.view(-1)

    return torch.stack(windows), sum_flights, flight_len


def convert_to_windows_with_labels(data, labels, n_window, dataset, model_name,th):
    skip = 0
    sum_flights = 0
    tmp = 0
    flight_len = []
    windows = []
    w_size = n_window
    flight_boundaries = []

    # 标识每个架次的边界
    for i, g in enumerate(data):
        if i >= w_size and abs(data[i][0] - data[i-1][0]) > th:
            flight_boundaries.append(i)
    
    flight_boundaries.append(len(data))  # 加入最后一段的边界

    # 计算多个窗口大小的全局趋势
    global_trend_5000 = calculate_trends_by_flights(data, flight_boundaries, n_window*100)

    label_windows = []

    for i, g in enumerate(data): 
        if skip > 0:
            skip -= 1
            continue
        if i >= w_size: 
            w = data[i-w_size:i]
            trend_5000 = global_trend_5000[i-w_size:i]
        else: 
            w = data[0:w_size]
            trend_5000 = global_trend_5000[0:w_size]
            
        if "YL" in dataset:
            if abs(w[w_size-1][0] - w[w_size-2][0]) > th:
                flight_len.append(i - tmp)
                tmp = i
                sum_flights += 1
                skip = w_size
                continue

        # 添加架次信息到时间窗中
        flight_info = torch.tensor([[sum_flights]] * w_size)  # 将 sum_flights 转换为形状为 (50, 1) 的张量
        if 'TransformerBasicBottleneckScaling' in model_name:
            w = torch.cat((w, flight_info), dim=1)

        # 添加全局趋势到时间窗中
        if 'TransformerBasicBottleneckScaling' in model_name:
            w = torch.cat((w, trend_5000[:,0:6]), dim=1)

        windows.append(w if 'TranAD' in model_name or 'Attention' in model_name or 'TransformerBasicBottleneckScaling' in model_name else w) #else w.view(-1)

        # 对应时间窗口的标签
        label_windows.append(labels[i]) 

    return torch.stack(windows), torch.tensor(label_windows), sum_flights, flight_len


def load_dataset(dataset):
	folder = os.path.join(output_folder, dataset)
	if not os.path.exists(folder):
		raise Exception('Processed Data not found.')
	loader = []
	for file in ['train', 'test', 'labels']:
		if dataset == 'SMD': file = 'machine-1-1_' + file
		if dataset == 'SMAP': file = 'P-1_' + file
		if dataset == 'MSL': file = 'C-1_' + file
		if dataset == 'UCR': file = '136_' + file
		if dataset == 'NAB': file = 'ec2_request_latency_system_failure_' + file
		#if dataset == 'YL': file = 'resampled_' + file
		if "YL" in dataset:
			if file == 'labels':
				file = 'labels'# 经过调整后的labels

		loader.append(np.load(os.path.join(folder, f'{file}.npy')))
	# loader = [i[:, debug:debug+1] for i in loader]
	if args.less: loader[0] = cut_array(0.2, loader[0])
	train_loader = torch.utils.data.DataLoader(loader[0], batch_size=loader[0].shape[0])
	test_loader = torch.utils.data.DataLoader(loader[1], batch_size=loader[1].shape[0])
	labels = loader[2]
	return train_loader, test_loader, labels

def save_model(model, optimizer, scheduler, epoch, accuracy_list):
	folder = f'checkpoints/{args.model}_{args.dataset}/'
	os.makedirs(folder, exist_ok=True)
	file_path = f'{folder}/model.ckpt'
	torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'accuracy_list': accuracy_list}, file_path)

def load_model(modelname, dims, num_flights1=None, max_len_per_flight1=None,num_flights2=None, max_len_per_flight2=None):
	import src.models
	model_class = getattr(src.models, modelname)
	if("3" in modelname or "5" in modelname):
		model = model_class(dims, num_flights1, max_len_per_flight1,num_flights2, max_len_per_flight2)
	else:
		model = model_class(dims)
	# Keep OmniAnomaly in float32 for performance and to match batched path; others remain in float64 for backward-compat
	if 'OmniAnomaly' in modelname:
		model = model.float()
	else:
		model = model.double()
	optimizer = torch.optim.AdamW(model.parameters() , lr=model.lr, weight_decay=1e-5)
	scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 5, 0.9)
	fname = f'checkpoints/{args.model}_{args.dataset}/model.ckpt'
	
	if os.path.exists(fname) and (not args.retrain or args.test):
		if("TransformerBasicBottleneckScaling" in model.name):
			# 检查CUDA是否可用
			if torch.cuda.is_available():
			# 指定使用的GPU设备，例如'cuda:0'或'cuda:1'
				device = torch.device('cuda:0')  # 改为'cuda:1'来使用第二个GPU
			# 移动模型到指定的GPU
				model.to(device)
			else:
				raise SystemError("CUDA is not available")

		print(f"{color.GREEN}Loading pre-trained model: {model.name}{color.ENDC}")
		checkpoint = torch.load(fname)
		# for name, param in checkpoint['model_state_dict'].items():
		# 	print(f"{name}: {param.shape}")

		model.load_state_dict(checkpoint['model_state_dict'])
		optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
		scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
		epoch = checkpoint['epoch']
		accuracy_list = checkpoint['accuracy_list']
	else:
		print(f"{color.GREEN}Creating new model: {model.name}{color.ENDC}")
		epoch = -1; accuracy_list = []
	return model, optimizer, scheduler, epoch, accuracy_list

def backprop(epoch, model, data, dataO, optimizer, scheduler, training = True):
	l = nn.MSELoss(reduction = 'mean' if training else 'none')
	# feats = dataO.shape[1]
	feats = 6

	adjust = 0
	if args.dataset == 'YL4_Origin':
		adjust = 1
	device = torch.device('cuda:0')  # 改为'cuda:1'来使用第二个GPU
	if 'DAGMM' in model.name:
		l = nn.MSELoss(reduction = 'none')
		compute = ComputeLoss(model, 0.1, 0.005, 'cpu', model.n_gmm)
		n = epoch + 1; w_size = model.n_window
		l1s = []; l2s = []
		if training:
			for d in data:
				_, x_hat, z, gamma = model(d)
				l1, l2 = l(x_hat, d), l(gamma, d)
				l1s.append(torch.mean(l1).item()); l2s.append(torch.mean(l2).item())
				loss = torch.mean(l1) + torch.mean(l2)
				optimizer.zero_grad()
				loss.backward()
				optimizer.step()
			scheduler.step()
			tqdm.write(f'Epoch {epoch},\tL1 = {np.mean(l1s)},\tL2 = {np.mean(l2s)}')
			return np.mean(l1s)+np.mean(l2s), optimizer.param_groups[0]['lr']
		else:
			ae1s = []
			for d in data: 
				_, x_hat, _, _ = model(d)
				ae1s.append(x_hat)
			ae1s = torch.stack(ae1s)
			y_pred = ae1s[:, data.shape[1]-feats:data.shape[1]].view(-1, feats)
			loss = l(ae1s, data)[:, data.shape[1]-feats:data.shape[1]].view(-1, feats)
			return loss.detach().numpy(), y_pred.detach().numpy()
	if 'Attention' in model.name:
		l = nn.MSELoss(reduction = 'none')
		n = epoch + 1; w_size = model.n_window
		l1s = []; res = []
		if training:
			for d in data:
				ae, ats = model(d)
				# res.append(torch.mean(ats, axis=0).view(-1))
				l1 = l(ae, d)
				l1s.append(torch.mean(l1).item())
				loss = torch.mean(l1)
				optimizer.zero_grad()
				loss.backward()
				optimizer.step()
			# res = torch.stack(res); np.save('ascores.npy', res.detach().numpy())
			scheduler.step()
			tqdm.write(f'Epoch {epoch},\tL1 = {np.mean(l1s)}')
			return np.mean(l1s), optimizer.param_groups[0]['lr']
		else:
			ae1s, y_pred = [], []
			for d in data: 
				ae1 = model(d)
				y_pred.append(ae1[-1])
				ae1s.append(ae1)
			ae1s, y_pred = torch.stack(ae1s), torch.stack(y_pred)
			loss = torch.mean(l(ae1s, data), axis=1)
			return loss.detach().numpy(), y_pred.detach().numpy()
	elif 'OmniAnomaly' in model.name:
		# Batched training/inference for OmniAnomaly
		l = nn.MSELoss(reduction='none')
		# Ensure float32 for efficiency
		if isinstance(data, torch.Tensor):
			data_x = data.to(torch.float32)
		else:
			data_x = torch.tensor(data, dtype=torch.float32)
		dataset = torch.utils.data.TensorDataset(data_x)
		bs = model.batch if training else model.batch
		dataloader = torch.utils.data.DataLoader(dataset, batch_size=bs, shuffle=training)
		mses, klds = [], []
		if training:
			model.train()
			for (batch_x,) in dataloader:
				batch_x = batch_x.to(device)
				# batch_x: (B, w_size, feats) -> (w_size, B, feats)
				seq = batch_x.permute(1, 0, 2)
				y_pred, mu, logvar, _ = model(seq, None)
				# compare against last element of window
				elem = batch_x[:, -1, :]
				MSE = l(y_pred, elem)  # (B, feats)
				# KLD per-sample
				KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)  # (B,)
				loss = torch.mean(torch.mean(MSE, dim=1) + model.beta * KLD)
				mses.append(torch.mean(MSE).item()); klds.append(torch.mean(model.beta * KLD).item())
				optimizer.zero_grad()
				loss.backward()
				optimizer.step()
			scheduler.step()
			tqdm.write(f'Epoch {epoch},\tMSE = {np.mean(mses)},\tKLD = {np.mean(klds)}')
			return (np.mean(mses) + np.mean(klds)), optimizer.param_groups[0]['lr']
		else:
			model.eval()
			all_pred = []
			all_elem = []
			with torch.no_grad():
				for (batch_x,) in dataloader:
					batch_x = batch_x.to(device)
					seq = batch_x.permute(1, 0, 2)
					y_pred, _, _, _ = model(seq, None)
					all_pred.append(y_pred)
					all_elem.append(batch_x[:, -1, :])
			all_pred = torch.cat(all_pred, dim=0)
			all_elem = torch.cat(all_elem, dim=0)
			MSE = l(all_pred, all_elem)  # (N, feats)
			loss = MSE.detach().cpu().numpy()
			y_np = all_pred.detach().cpu().numpy()
			# Return per-window channel-wise loss and predictions consistent with others
			return loss, y_np
		# 	for i, d in enumerate(data):
		# 		print("d:"+str(d.shape))
		# 		# print("i:"+str(i.shape))
		# 		y_pred, mu, logvar, hidden = model(d, hidden if i else None)
		# 		MSE = l(y_pred, d)
		# 		KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=0)
		# 		loss = MSE + model.beta * KLD
		# 		mses.append(torch.mean(MSE).item()); klds.append(model.beta * torch.mean(KLD).item())
		# 		optimizer.zero_grad()
		# 		loss.backward()
		# 		optimizer.step()
		# 	tqdm.write(f'Epoch {epoch},\tMSE = {np.mean(mses)},\tKLD = {np.mean(klds)}')
		# 	scheduler.step()
		# 	return loss.item(), optimizer.param_groups[0]['lr']
		# else:
		# 	y_preds = []
		# 	for i, d in enumerate(data):
		# 		y_pred, _, _, hidden = model(d, hidden if i else None)
		# 		y_preds.append(y_pred)
		# 	y_pred = torch.stack(y_preds)
		# 	MSE = l(y_pred, data)
		# 	return MSE.detach().numpy(), y_pred.detach().numpy()
	elif 'USAD' in model.name:
		l = nn.MSELoss(reduction = 'none')
		n = epoch + 1; w_size = model.n_window
		l1s, l2s = [], []

		l = nn.MSELoss(reduction = 'none')
		data_x = torch.DoubleTensor(data); dataset = torch.utils.data.TensorDataset(data_x, data_x)
		#print(dataset.tensors[0].shape)
		# bs = model.batch if training else len(data)
		bs = model.batch
		if training:
					dataloader = torch.utils.data.DataLoader(dataset, batch_size = bs)
		else:
				dataloader = torch.utils.data.DataLoader(dataset, batch_size = bs, shuffle=False)
		n = epoch + 1; w_size = model.n_window
		l1s, l2s = [], []
		if training:
			for d,_ in dataloader:
				#print(d.shape)
				d = d.to(device)
				#d = d[:,:,:6]
				#print(d.shape)
				ae1s, ae2s, ae2ae1s = model(d)
				l1 = (1 / n) * l(ae1s, d) + (1 - 1/n) * l(ae2ae1s, d)
				l2 = (1 / n) * l(ae2s, d) - (1 - 1/n) * l(ae2ae1s, d)
				l1s.append(torch.mean(l1).item()); l2s.append(torch.mean(l2).item())
				loss = torch.mean(l1 + l2)
				optimizer.zero_grad()
				loss.backward()
				optimizer.step()
			scheduler.step()
			tqdm.write(f'Epoch {epoch},\tL1 = {np.mean(l1s)},\tL2 = {np.mean(l2s)}')
			return np.mean(l1s)+np.mean(l2s), optimizer.param_groups[0]['lr']
		else:
			with torch.no_grad():
				ae1s, ae2s, ae2ae1s = [], [], []
				for d,_ in dataloader: 
					#d = d.to('cuda')
					d = d.to(device)
					#d = d[:,:,:6]
					ae1, ae2, ae2ae1 = model(d)
					# print(ae1.shape)
					ae1s.append(ae1); ae2s.append(ae2); ae2ae1s.append(ae2ae1)
				# ae1s, ae2s, ae2ae1s = torch.stack(ae1s), torch.stack(ae2s), torch.stack(ae2ae1s)
				# 假设连接维度是0
				y_pred = torch.cat(ae1s).detach().cpu().numpy()[:, w_size-1, :6]
				print("y_pred"+str(y_pred.shape))
				ae1s = torch.cat(ae1s, dim=0)
				ae2s = torch.cat(ae2s, dim=0)
				ae2ae1s = torch.cat(ae2ae1s, dim=0)
				data = data.to(device)  # 假设 data 原本在 CPU
				ae1s = ae1s.to(device)  # 如果 ae1s 也在 CPU
				ae2ae1s = ae2ae1s.to(device)  # 如果 ae2ae1s 也在 CPU
				# y_pred = ae1s[:, data.shape[1]-feats:data.shape[1]].view(-1, feats)
				# print(1)
				# print(ae1s[:, data.shape[1]-feats:data.shape[1]].shape)
				# y_pred = ae1s[:, data.shape[1]-feats:data.shape[1]].reshape(-1, feats)
				# print(y_pred.shape)
				loss = 0.1 * l(ae1s, data) + 0.9 * l(ae2ae1s, data)
				# print("loss"+str(loss.shape))
				# loss = loss[:, data.shape[1]-feats:data.shape[1]].reshape(-1, feats)
				# print("loss"+str(loss.shape))
				# return loss.detach().cpu().numpy(), y_pred.detach().cpu().numpy()
				return np.mean(loss.detach().cpu().numpy(), axis=1), y_pred
				#np.mean(torch.cat(l1s).detach().cpu().numpy(), axis=1)
	elif model.name in ['GDN', 'MTAD_GAT', 'MSCRED', 'CAE_M']:
		l = nn.MSELoss(reduction = 'none')
		n = epoch + 1; w_size = model.n_window
		l1s = []
		if training:
			for i, d in enumerate(data):
				d = d.to(device)
				if 'MTAD_GAT' in model.name: 
					x, h = model(d, h if i else None)
				else:
					x = model(d)
				loss = torch.mean(l(x, d))
				l1s.append(torch.mean(loss).item())
				optimizer.zero_grad()
				loss.backward()
				optimizer.step()
			tqdm.write(f'Epoch {epoch},\tMSE = {np.mean(l1s)}')
			return np.mean(l1s), optimizer.param_groups[0]['lr']
		else:
			xs = []
			for d in data: 
				d = d.to(device)
				if 'MTAD_GAT' in model.name: 
					x, h = model(d, None)
				else:
					x = model(d)
				xs.append(x)
			xs = torch.stack(xs)
			y_pred = xs[:, data.shape[1]-feats:data.shape[1]].view(-1, feats)
			loss = l(xs, data)
			loss = loss[:, data.shape[1]-feats:data.shape[1]].view(-1, feats)
			return loss.detach().numpy(), y_pred.detach().numpy()
	elif 'GAN' in model.name:
		l = nn.MSELoss(reduction = 'none')
		bcel = nn.BCELoss(reduction = 'mean')
		msel = nn.MSELoss(reduction = 'mean')
		real_label, fake_label = torch.tensor([0.9]), torch.tensor([0.1]) # label smoothing
		real_label, fake_label = real_label.type(torch.DoubleTensor), fake_label.type(torch.DoubleTensor)
		n = epoch + 1; w_size = model.n_window
		mses, gls, dls = [], [], []
		if training:
			for d in data:
				# training discriminator
				d = d.to(device)
				model.discriminator.zero_grad()
				_, real, fake = model(d)
				dl = bcel(real, real_label) + bcel(fake, fake_label)
				dl.backward()
				model.generator.zero_grad()
				optimizer.step()
				# training generator
				z, _, fake = model(d)
				mse = msel(z, d) 
				gl = bcel(fake, real_label)
				tl = gl + mse
				tl.backward()
				model.discriminator.zero_grad()
				optimizer.step()
				mses.append(mse.item()); gls.append(gl.item()); dls.append(dl.item())
				# tqdm.write(f'Epoch {epoch},\tMSE = {mse},\tG = {gl},\tD = {dl}')
			tqdm.write(f'Epoch {epoch},\tMSE = {np.mean(mses)},\tG = {np.mean(gls)},\tD = {np.mean(dls)}')
			return np.mean(gls)+np.mean(dls), optimizer.param_groups[0]['lr']
		else:
			outputs = []
			for d in data: 
				d = d.to(device)
				z, _, _ = model(d)
				outputs.append(z)
			outputs = torch.stack(outputs)
			y_pred = outputs[:, data.shape[1]-feats:data.shape[1]].view(-1, feats)
			loss = l(outputs, data)
			loss = loss[:, data.shape[1]-feats:data.shape[1]].view(-1, feats)
			return loss.detach().numpy(), y_pred.detach().numpy()
	elif 'TranAD' in model.name:
		l = nn.MSELoss(reduction = 'none')
		data_x = torch.DoubleTensor(data)
		# data_x = torch.FloatTensor(data)
		# 将数据类型从 double 转换为 float
		# data_x = data_x.to(torch.float32)
		dataset = torch.utils.data.TensorDataset(data_x, data_x)
		#print(dataset.tensors[0].shape)
		bs = model.batch if training else len(data)
		# bs = model.batch
		# bs = model.batch
		#dataloader = torch.utils.data.DataLoader(dataset, batch_size = bs,pin_memory=True)
		if training:
				dataloader = torch.utils.data.DataLoader(dataset, batch_size = bs, pin_memory=True)
		else:
			dataloader = torch.utils.data.DataLoader(dataset, batch_size = bs, shuffle=False, pin_memory=True)
		n = epoch + 1; w_size = model.n_window
		l1s, l2s = [], []
		if training:
			for d, _ in dataloader:
				d = d.to(device)
				local_bs = d.shape[0]
				adjust = 0
				if args.dataset == 'YL4_Origin':
					adjust = 1
				if("YL" in args.dataset):
					d = d[:,:,:6+adjust]
					window = d.permute(1, 0, 2)
					elem = window[-1, :, :].view(1, local_bs, feats+adjust)
				else:
					d = d[:,:,:]
					window = d.permute(1, 0, 2)
					elem = window[-1, :, :].view(1, local_bs, -1)
				# print("0000000000000000000"+str(d.shape))
				# print("1111111111111111111"+str(window.shape))
				# print("2222222222222222222"+str(elem.shape))
				z = model(window, elem)
				#print(z[0].shape)
				l1 = l(z, elem) if not isinstance(z, tuple) else (1 / n) * l(z[0], elem) + (1 - 1/n) * l(z[1], elem)
				if isinstance(z, tuple): z = z[1]
				l1s.append(torch.mean(l1).item())
				loss = torch.mean(l1)
				optimizer.zero_grad()
				loss.backward(retain_graph=True)
				optimizer.step()
			scheduler.step()
			tqdm.write(f'Epoch {epoch},\tL1 = {np.mean(l1s)}')
			return np.mean(l1s), optimizer.param_groups[0]['lr']
		# else:
		# 	with torch.no_grad():
		# 		model.eval()
		# 		l1s = []
		# 		recons = []

		# 		for d, _ in dataloader:
		# 			d = d.to(device)
		# 			d = d[:,:,:6]
		# 			window = d.permute(1, 0, 2)
		# 			local_bs = d.shape[0]
		# 			elem = window[-1, :, :].view(1, local_bs, feats)
		# 			z = model(window, elem)
		# 			# print(type(z), z)
		# 			if isinstance(z, tuple): z = z[1]
		# 			recons.append(z[0])
		# 			#print("z:"+str(z[0].shape))
		# 			loss = l(z, elem)[0]
		# 			#print("loss:"+str(loss.shape))
		# 			l1s.append(loss)
		# 		#print("111111111111111111111111111111111111111111111111")
		# 		return torch.cat(l1s).detach().cpu().numpy(), torch.cat(recons).detach().cpu().numpy()
		# 		# return loss.detach().cpu().numpy(), z.detach().cpu().numpy()[0]
		else:
			with torch.no_grad():
				for d, _ in dataloader:
					d = d.to(device)
					d = d[:60000,:,:]
					local_bs = d.shape[0]
					adjust = 0
					print(d.shape)
					if args.dataset == 'YL4_Origin':
						adjust = 1
					if("YL" in args.dataset):
						d = d[:,:,:6+adjust]
						window = d.permute(1, 0, 2)
						elem = window[-1, :, :].view(1, local_bs, feats+adjust)
					else:
						d = d[:,:,:]
						window = d.permute(1, 0, 2)
						elem = window[-1, :, :].view(1, local_bs, -1)
					z = model(window, elem)
					if isinstance(z, tuple): z = z[1]
				loss = l(z, elem)[0]
				return loss.detach().cpu().numpy(), z.detach().cpu().numpy()[0]
	elif 'TransformerVAE' in model.name:
		l = nn.MSELoss(reduction = 'none')
		data_x = torch.DoubleTensor(data); dataset = torch.utils.data.TensorDataset(data_x, data_x)
		
		bs = model.batch if training else len(data)
		dataloader = torch.utils.data.DataLoader(dataset, batch_size = bs)
		n = epoch + 1; w_size = model.n_window
		l1s, l2s = [], []
		if training:
			for d, _ in dataloader:
				d = d.to(device)
				local_bs = d.shape[0]
				window = d
				# elem = window[-1, :, :].view(1, local_bs, feats)
				elem =window
				# print("elem:"+str(elem.shape))
				# print("window:"+str(window.shape))
				z, mu, logvar = model(window, elem)
				# print(z.shape)
				l1 = l(z, elem) if not isinstance(z, tuple) else (1 / n) * l(z[0], elem) + (1 - 1/n) * l(z[1], elem)
            	# Add the KL divergence loss for VAE
				kl_divergence = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
				l1s.append(torch.mean(l1).item())
				loss = torch.mean(l1) + kl_divergence
				optimizer.zero_grad()
				loss.backward(retain_graph=True)
				optimizer.step()
			scheduler.step()
			tqdm.write(f'Epoch {epoch},\tL1 = {np.mean(l1s)}')
			return np.mean(l1s), optimizer.param_groups[0]['lr']
		else:
			for d, _ in dataloader:
				d = d.to(device)
				window = d
				# elem = window[-1, :, :].view(1, bs, feats)
				elem = window
				z, _, _ = model(window, elem)
		loss = l(z, elem)[0]
		return loss.detach().cpu().numpy(), z.detach().cpu().numpy()[0]
	elif 'TransformerBasicBottleneckScaling0' in model.name: #多维度 多数据 添加架次信息
		l = nn.MSELoss(reduction = 'none')
		data_x = torch.DoubleTensor(data); dataset = torch.utils.data.TensorDataset(data_x, data_x)
		#print(dataset.tensors[0].shape)
		# bs = model.batch if training else len(data)
		bs = model.batch
		if training:
				dataloader = torch.utils.data.DataLoader(dataset, batch_size = bs)
		else:
				dataloader = torch.utils.data.DataLoader(dataset, batch_size = bs, shuffle=False)
		n = epoch + 1; w_size = model.n_window
		l1s, l2s = [], []
		
		if training:
			for d, _ in dataloader:
				d = d.to(device)
				local_bs = d.shape[0]
				window01 = d[:,:,:6]
				window02 = d[:, :, 6:8]
				window03 = d[:, :, 8:11]
				window04 = d[:, :, 11:12]
				#elem = window[-1, :, :].view(1, local_bs, feats)
				elem =window01
				#print("1111111111111111111"+str(window.shape))
				#print(1)
				if '0504' in model.name :
					window05 = d[:, :, 12:18]
					z = model(window01, window02, window03, window04, window05, elem)
				elif '3' in model.name or '5' in model.name :
					z = model(window01, window02, window03, window04, elem)
				else:
					z = model(window01, window02, window03, elem)
				#print(2)
				#print(z[0].shape)
				l1 = l(z, elem) if not isinstance(z, tuple) else (1 / n) * l(z[0], elem) + (1 - 1/n) * l(z[1], elem)
				if isinstance(z, tuple): z = z[1]
				l1s.append(torch.mean(l1).item())
				loss = torch.mean(l1)
				optimizer.zero_grad()
				loss.backward(retain_graph=True)
				optimizer.step()
			scheduler.step()
			tqdm.write(f'Epoch {epoch},\tL1 = {np.mean(l1s)}')
			return np.mean(l1s), optimizer.param_groups[0]['lr']
		else:
			with torch.no_grad():
				model.eval()
				l1s = []
				recons = []
				for d, _ in dataloader:
					d = d.to(device)
					local_bs = d.shape[0]
					#window = d.view(-1, local_bs)
					#z = model(window, window).squeeze()
					window01 = d[:,:,:6]
					window02 = d[:, :, 6:8]
					window03 = d[:, :, 8:11]
					window04 = d[:, :, 11:12]
					elem =window01
					if '0504' in model.name :
						window05 = d[:, :, 12:18]
						z = model(window01, window02, window03, window04, window05, elem)
					elif '3' in model.name or '5' in model.name :
						z = model(window01, window02, window03, window04, elem)
					else:
						z = model(window01, window02, window03, elem)
					recons.append(z)
					#window = d.view(local_bs, -1)
					#z = model(window)
					#recons.append(z)
					loss = l(z, window01)
					l1s.append(loss)
					# loss.shape = batch x win_size x nr_feats, append 
					#l1s.append(loss.reshape(-1, loss.shape[2]).detach().cpu())
				#print(loss.shape)
				
			#return torch.cat(l1s).detach().cpu().numpy()[:, 0, :], torch.cat(recons).detach().cpu().numpy()[:, 0, :]
			# print("123213123123:"+str(np.mean(torch.cat(l1s).detach().cpu().numpy(), axis=1).shape))
			return np.mean(torch.cat(l1s).detach().cpu().numpy(), axis=1), torch.cat(recons).detach().cpu().numpy()[:, w_size-1, :]
	elif 'TransformerBasicBottleneckScaling' in model.name:
		l = nn.MSELoss(reduction = 'none')
		data_x = torch.DoubleTensor(data); dataset = torch.utils.data.TensorDataset(data_x, data_x)
		#print(dataset.tensors[0].shape)
		# bs = model.batch if training else len(data)
		bs = model.batch
		if training:
				dataloader = torch.utils.data.DataLoader(dataset, batch_size = bs)
		else:
				dataloader = torch.utils.data.DataLoader(dataset, batch_size = bs, shuffle=False)
		n = epoch + 1; w_size = model.n_window
		l1s, l2s = [], []
		if training:
			for d, _ in dataloader:
				d = d.to(device)
				d = d[:,:,:6]
				local_bs = d.shape[0]
				window = d
				#elem = window[-1, :, :].view(1, local_bs, feats)
				elem =window
				#print("1111111111111111111"+str(window.shape))
				z = model(window, elem)
				#print(z[0].shape)
				l1 = l(z, elem) if not isinstance(z, tuple) else (1 / n) * l(z[0], elem) + (1 - 1/n) * l(z[1], elem)
				if isinstance(z, tuple): z = z[1]
				l1s.append(torch.mean(l1).item())
				loss = torch.mean(l1)
				optimizer.zero_grad()
				loss.backward(retain_graph=True)
				optimizer.step()
			scheduler.step()
			tqdm.write(f'Epoch {epoch},\tL1 = {np.mean(l1s)}')
			return np.mean(l1s), optimizer.param_groups[0]['lr']
		else:
			with torch.no_grad():
				model.eval()
				l1s = []
				recons = []
				for d, _ in dataloader:
					d = d.to(device)
					d = d[:,:,:6]
					local_bs = d.shape[0]
                	#window = d.view(-1, local_bs)
                	#z = model(window, window).squeeze()
					window = d
					z = model(window, window)
					recons.append(z)
                	#window = d.view(local_bs, -1)
                	#z = model(window)
                	#recons.append(z)
					loss = l(z, window)
					l1s.append(loss)
                	# loss.shape = batch x win_size x nr_feats, append 
                	#l1s.append(loss.reshape(-1, loss.shape[2]).detach().cpu())
            	#print(loss.shape)
				
			#return torch.cat(l1s).detach().cpu().numpy()[:, 0, :], torch.cat(recons).detach().cpu().numpy()[:, 0, :]
			return np.mean(torch.cat(l1s).detach().cpu().numpy(), axis=1), torch.cat(recons).detach().cpu().numpy()[:, 0, :]
	else:
		y_pred = model(data)
		loss = l(y_pred, data)
		if training:
			tqdm.write(f'Epoch {epoch},\tMSE = {loss}')
			optimizer.zero_grad()
			loss.backward()
			optimizer.step()
			scheduler.step()
			return loss.item(), optimizer.param_groups[0]['lr']
		else:
			return loss.detach().numpy(), y_pred.detach().numpy()

def list_sum(lst):
    total_sum = 0
    for num in lst:
        total_sum += num
    return total_sum

def normalize_min_max(values):
    min_val = np.min(values)
    max_val = np.max(values)
    return (values - min_val) / (max_val - min_val)

def adjust_loss(loss, threshold, scale_up=100, scale_down=0.5, adjust_rate=2):
    """
    根据阈值调整loss。
    如果loss超过阈值，乘以scale_up；
    如果loss低于阈值，乘以scale_down。
    """
    # 初始化调整后的loss数组
    print("loss:"+str(loss.shape))
    print("threshold:"+str(threshold.shape))
    adjusted_loss = np.zeros_like(loss)
    # 计算loss和阈值的差异
    difference = loss - threshold

    # 计算差异的平均绝对值，并用差异的最大值进行规范化
    mean_abs_difference = np.mean(np.abs(difference)) / np.max(np.abs(difference))

    # 根据规范化的平均差异动态调整缩放因子
    scale_up = scale_up + adjust_rate * mean_abs_difference
    scale_down = scale_down + adjust_rate * mean_abs_difference
    print("scale_up"+str(scale_up))
    print("scale_down"+str(scale_down))
    for i in range(loss.shape[1]):  # 遍历每个维度
        for j in range(loss.shape[0]):  # 遍历每个时间点
            if loss[j, i] > threshold[j,i]:
                adjusted_loss[j, i] += (loss[j, i]-threshold[j,i]) * scale_up
            else:
                adjusted_loss[j, i] -= (threshold[j,i]-loss[j, i]) * scale_down
    return adjusted_loss


# 学习式无监督校准：基于训练分布的稳健标准化（z-score），输出连续校准分数
def calibrate_loss_robust(loss, train_loss, eps=1e-9):
    """
    使用训练集分布对测试 loss 做标准化：z = (loss - mean_train) / std_train
    按通道逐元素处理；返回与 loss 同形状的连续分数。
    """
    mu = np.mean(train_loss, axis=0)
    sigma = np.std(train_loss, axis=0) + eps
    return (loss - mu) / (sigma * 600) ##因为train的Loss很小，所以需要放大200倍


# 保形阈值：用训练 loss 的 (1-alpha) 分位数作为阈值；输出超阈值距离分数
def calibrate_loss_conformal(loss, train_loss, alpha=0.01):
    """
    返回:
      calibrated: max(0, loss - q_{1-alpha}(train_loss)) 与 loss 同形状
      thresh:     每维度阈值数组 (与 loss 列数一致)
    """
    # 逐维度分位数阈值
    conf_th = np.quantile(train_loss, 1.0 - alpha, axis=0)
    # 将二者形状对齐以便广播
    if conf_th.ndim == 1:
        conf_th = np.broadcast_to(conf_th, loss.shape)
    calibrated = np.maximum(0.0, loss - conf_th) * 70
    return calibrated, conf_th

def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     # random.seed(seed)
     torch.backends.cudnn.deterministic = True
if __name__ == '__main__':
	use_gpu = torch.cuda.is_available()
	print(use_gpu)

	# Use CLI-provided seed
	setup_seed(args.seed)
	#     # 设置随机数种子以保证结果的可复现性
	# torch.manual_seed(2024)  # 你可以选择任何你喜欢的数字
	# if use_gpu:
	# 	torch.cuda.manual_seed(2024)  # 对于CPU和GPU都设置相同的种子
	# 	torch.cuda.manual_seed_all(2024)  # 如果使用多GPU，确保所有GPU使用相同的种子
    #     # 以下两个设置可能不需要，但可以提供额外的随机数生成器的种子
	# 	torch.backends.cudnn.deterministic = True
	# 	torch.backends.cudnn.benchmark = False
	# else:
	# 	torch.manual_seed(2024)  # 对于仅使用CPU的情况，只设置CPU的种子



	train_loader, test_loader, labels = load_dataset(args.dataset)
	if args.model in ['MERLIN']:
		eval(f'run_{args.model.lower()}(test_loader, labels, args.dataset)')
	print(labels.shape)

	## Prepare data
	trainD, testD = next(iter(train_loader)), next(iter(test_loader))
	print(trainD.shape)
	#print(trainD.dtype)
	# if args.model == 'TranAD':
	# 	labels= labels[:10000,:]
	# 	trainD =trainD[:10000,:]
	# 	testD = testD[:10000,:]
	if args.dataset == 'YL4_Origin':
		labels= labels[:,1:]
		trainD =trainD[:,1:]
		testD = testD[:,1:]

	trainO, testO = trainD, testD
	n_window = 50
	if("301" in args.dataset):
		trainD, sum_1, flight_len_1 = convert_to_windows(trainD, n_window, args.dataset, args.model,1)
		testD, labels, sum_2, flight_len_2 = convert_to_windows_with_labels(testD, labels, n_window, args.dataset, args.model,1)
	else:
		trainD, sum_1, flight_len_1 = convert_to_windows(trainD, n_window, args.dataset, args.model,0.15)
		testD, labels, sum_2, flight_len_2 = convert_to_windows_with_labels(testD, labels, n_window, args.dataset, args.model,0.15)
	#testD, sum_2, flight_len_2 = convert_to_windows(testD, n_window, args.dataset, args.model)
	# testD, labels, sum_2, flight_len_2 = convert_to_windows_with_labels(testD, labels, n_window, args.dataset, args.model)
	print(labels.shape)
	print("testD:"+str(testD.shape))
	sum_1 += 1
	sum_2 += 1
	flight_len_1.append(trainD.shape[0]-list_sum(flight_len_1))
	flight_len_2.append(testD.shape[0]-list_sum(flight_len_2))
	print("trainD:"+str(trainD.shape))
	print("sum1:"+str(sum_1))
	print("flight_len_1:"+str(flight_len_1))
	print("sum2:"+str(sum_2))
	print("flight_len_2:"+str(flight_len_2))
	#print("trainD[5194][1][11]:"+str(trainD[5194][1][11]))
	#print("trainD[5197][1][11]:"+str(trainD[5197][1][11]))
	#print("trainD[56255][1][11]:"+str(trainD[56255][1][11]))
	#print("testD[1][1][11]:"+str(testD[1][1][11]))
	#print("testD[6760][1][11]:"+str(testD[6760][1][11]))
	#print("testD[-1][1][11]:"+str(testD[-1][1][11]))
	# print(labels.shape[1]) # 因为Labels改过了，所以这里不是dims不应该继续用这个了，注释掉
	print(testD.shape[2])
	model, optimizer, scheduler, epoch, accuracy_list = load_model(args.model, testD.shape[2], sum_1, flight_len_1, sum_2, flight_len_2)#修改dims


	# if("TransformerBasicBottleneckScaling" in model.name):
	# 	# 检查CUDA是否可用
	# 	if torch.cuda.is_available():
	# 	# 指定使用的GPU设备，例如'cuda:0'或'cuda:1'
	# 		device = torch.device('cuda:0')  # 改为'cuda:1'来使用第二个GPU
	# 	# 移动模型到指定的GPU
	# 		model.to(device)
	# 	else:
	# 		raise SystemError("CUDA is not available")

	if torch.cuda.is_available():
	# 指定使用的GPU设备，例如'cuda:0'或'cuda:1'
		device = torch.device('cuda:0')  # 改为'cuda:1'来使用第二个GPU
	# 移动模型到指定的GPU
		model.to(device)
	else:
		raise SystemError("CUDA is not available")
	
	### Training phase
	num_epochs = 0
	if not args.test:
		print(f'{color.HEADER}Training {args.model} on {args.dataset}{color.ENDC}')
		num_epochs = 20; e = epoch + 1; start = time()
		for e in tqdm(list(range(epoch+1, epoch+num_epochs+1))):
			print(trainD.shape)
			lossT, lr = backprop(e, model, trainD, trainO, optimizer, scheduler)
			accuracy_list.append((lossT, lr))
		print(color.BOLD+'Training time: '+"{:10.4f}".format(time()-start)+' s'+color.ENDC)
		save_model(model, optimizer, scheduler, e, accuracy_list)
		plot_accuracies(accuracy_list, f'{args.model}_{args.dataset}')

	### Testing phase
	torch.zero_grad = True
	model.eval()
	print(f'{color.HEADER}Testing {args.model} on {args.dataset}{color.ENDC}')

	loss, y_pred = backprop(0, model, testD, testO, optimizer, scheduler, training=False)
	print(loss.shape)
	print(y_pred.shape)
	### Scores
	df = pd.DataFrame()
	lossT, T_pred = backprop(0, model, trainD, trainO, optimizer, scheduler, training=False)

	# 应用归一化 新增
	# lossT = normalize_min_max(lossT)
	# loss = normalize_min_max(loss)
	baocun = []
	plotter01(f'{args.model}_{args.dataset}_train_{num_epochs}', trainO, T_pred, lossT, model.n_window)

	# 默认整体异常一致
	if labels.shape[1] == 1:
    	# 复制扩展到第二维度为6
		labels = np.tile(labels, (1, loss.shape[1]))
	print(loss.shape[1])
	print(labels.shape)
	for i in range(loss.shape[1]):
		lt, l, ls = lossT[:, i], loss[:, i], labels[:, i]
		result, pred,_,_ = pot_eval(lt, l, ls); preds.append(pred)
		#print(type(result))
		#result_df = pd.DataFrame.from_dict(result, orient='index').T
		#df = df.append(result_df, ignore_index=True)
		df = df._append(result, ignore_index=True)
		baocun.append(result['threshold'])
	# preds = np.concatenate([i.reshape(-1, 1) + 0 for i in preds], axis=1)
	# pd.DataFrame(preds, columns=[str(i) for i in range(10)]).to_csv('labels.csv')
	# 从result中获取threshold，这里需要您确保result已经正确计算并包含了threshold
	# 假设result是一个列表，其中包含与loss每个维度对应的字典
	thresholds = np.array(baocun).T
    # 调整lossT和loss（可选：传统放缩 / 学习式校准 / 保形阈值）
    # lossT = adjust_loss(lossT, np.array(thresholds))




	# 定义超参数的范围
	# scale_up_values = [50, 100, 150, 200]
	# scale_down_values = [0.1, 0.5, 1.0]
	# adjust_rate_values = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]


	# # 打开一个文件以写入结果
	# with open('grid_search_results02.txt', 'w') as f:
	# 	# 网格搜索
	# 	for scale_up in scale_up_values:
	# 		for scale_down in scale_down_values:
	# 			for adjust_rate in adjust_rate_values:
	# 				# 调整损失
	# 				adjusted_loss = adjust_loss(loss, np.array(thresholds), scale_up=scale_up, scale_down=scale_down, adjust_rate=adjust_rate)

	# 				# 计算最终损失
	# 				lossTfinal, lossFinal = np.mean(lossT, axis=1), np.mean(adjusted_loss, axis=1)

	# 				# 处理标签
	# 				labelsFinal = (np.sum(labels, axis=1) >= 1) + 0

	# 				# 评估结果
	# 				result, _, f1_curve, k_values = pot_eval(lossTfinal, lossFinal, labelsFinal)
	# 				result.update(hit_att(adjusted_loss, labels))
	# 				result.update(ndcg(adjusted_loss, labels))
					
	# 				# 仅记录 F1、f1k-AUC 和 ROC/AUC 到文件
	# 				f1_score = result.get('f1', 'N/A')
	# 				f1k_auc = result.get('f1k-AUC', 'N/A')
	# 				roc_auc = result.get('ROC/AUC', 'N/A')

	# 				f.write(f'Scale Up: {scale_up}, Scale Down: {scale_down}, Adjust Rate: {adjust_rate}\n')
	# 				f.write(f'F1: {f1_score}, f1k-AUC: {f1k_auc}, ROC/AUC: {roc_auc}\n')
	# 				f.write('---\n')  # 分隔符

	# 	print(df)
	# 	pprint(result)




	# 选择校准方式：'adjust'（原方案）、'robust'（学习式标准化）、'conformal'（保形阈值）
	calibration_method = 'conformal'
	if calibration_method == 'adjust':
		loss = adjust_loss(loss, np.array(thresholds))
	elif calibration_method == 'robust':
		# 基于训练分布（lossT）进行标准化校准
		loss = calibrate_loss_robust(loss, lossT)
		# thresholds = np.array(thresholds)*1.5
	elif calibration_method == 'conformal':
		# 使用保形阈值，将分数变为超阈值距离
		# alpha 可与 lm[0] 对齐（如 0.99 -> alpha=0.01）
		try:
			alpha = 1.0 - float(lm[0]) if isinstance(lm, (list, tuple)) else 0.01
		except Exception:
			alpha = 0.01
		loss, conf_th = calibrate_loss_conformal(loss, lossT, alpha=alpha)
	# thresholds = np.array(thresholds)*0.7
	lossTfinal, lossFinal = np.mean(lossT, axis=1), np.mean(loss, axis=1)

	# labels = labels.numpy()
	labelsFinal = (np.sum(labels, axis=1) >= 1) + 0
	
	result, _,f1_curve, k_values= pot_eval(lossTfinal, lossFinal, labelsFinal)
	result.update(hit_att(loss, labels))
	result.update(ndcg(loss, labels))
	plotter02(f'{args.model}_{args.dataset}_{num_epochs}', lossTfinal, lossFinal, labelsFinal,result['threshold'],f1_curve, k_values, result,model.n_window)

	### Plot curves
	#if not args.test:
	if 'TranAD' in model.name: testO = torch.roll(testO, 1, 0) 
	plotter(f'{args.model}_{args.dataset}_{num_epochs}', testO, y_pred, loss, labels,df['threshold'],model.n_window)
	print(df)
	pprint(result)
	#print(df.columns)
	#print(df['threshold'][0])
	# pprint(getresults2(df, result))
	# beep(4)
