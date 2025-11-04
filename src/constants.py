from src.parser import *
from src.folderconstants import *

# Threshold parameters
lm_d = {
		'SMD': [(0.99995, 1.04), (0.99995, 1.06)],
		'synthetic': [(0.999, 1), (0.999, 1)],
		'SWaT': [(0.993, 1), (0.993, 1)],
		'UCR': [(0.993, 1), (0.99935, 1)],
		'NAB': [(0.991, 1), (0.99, 1)],
		'SMAP': [(0.98, 1), (0.98, 1)],
		'MSL': [(0.97, 1), (0.999, 1.04)],
		'WADI': [(0.99, 1), (0.999, 1)],
		'MSDS': [(0.91, 1), (0.9, 1.04)],
		'MBA': [(0.87, 1), (0.93, 1.04)],
        'YL': [(0.87, 1), (0.93, 1.04)],
		'YL2': [(0.91, 1), (0.93, 1.04)],
        'YL3': [(0.89, 1), (0.93, 1.04)],
        'YL4': [(0.99, 1.05), (0.99, 0.96), (0.95, 1.04)],
        'YL4_Origin': [(0.99, 0.9), (0.99, 4.0), (0.95, 1.04)],
		'YL4_trainplus': [(0.96, 0.96), (0.99, 0.96), (0.95, 1.04)],
        'YL5': [(0.99, 0.90), (0.99, 0.90), (0.95, 1.04)],
        'YL_301': [(0.99, 0.96), (0.99, 0.96), (0.95, 1.04)],
	}
lm = lm_d[args.dataset][1 if 'TranAD' in args.model else 0]

# Hyperparameters
lr_d = {
		'SMD': 0.0001, 
		'synthetic': 0.0001, 
		'SWaT': 0.008, 
		'SMAP': 0.001, 
		'MSL': 0.002, 
		'WADI': 0.0001, 
		'MSDS': 0.001, 
		'UCR': 0.006, 
		'NAB': 0.009, 
		'MBA': 0.001, 
        'YL': 0.001, 
		'YL2': 0.001, 
        'YL3': 0.001, 
        'YL4': 0.001, 
        'YL4_Origin': 0.001,
		'YL4_trainplus': 0.001,
        'YL5': 0.001, 
        'YL_301': 0.001, 
	}
lr = lr_d[args.dataset]

# Debugging
percentiles = {
		'SMD': (98, 2000),
		'synthetic': (95, 10),
		'SWaT': (95, 10),
		'SMAP': (97, 5000),
		'MSL': (97, 150),
		'WADI': (99, 1200),
		'MSDS': (96, 30),
		'UCR': (98, 2),
		'NAB': (98, 2),
		'MBA': (99, 2),
        'YL': (98, 2),
        'YL2': (98, 2),
        'YL3': (98, 2),
        'YL4': (98, 2),
        'YL4_Origin': (98, 2), 
        'YL4_trainplus': (98, 2), 
        'YL5': (98, 2),
        'YL_301': (98, 2),
	}
percentile_merlin = percentiles[args.dataset][0]
cvp = percentiles[args.dataset][1]
preds = []
debug = 9