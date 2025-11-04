import numpy as np
from src.parser import *
from src.folderconstants import *
from src.spot import SPOT
from src.constants import *
from sklearn.metrics import *

def calc_point2point(predict, actual):
    """
    Calculate F1 score and Fc1 by predict and actual.
    Args:
        predict (np.ndarray): the predicted labels
        actual (np.ndarray): the actual labels
    Returns:
        f1 (float): The F1 score
        precision (float): The precision
        recall (float): The recall
        TP (int): True Positive count
        TN (int): True Negative count
        FP (int): False Positive count
        FN (int): False Negative count
        roc_auc (float): The ROC AUC score
        fc1 (float): The Composite F1 score
    """
    TP = np.sum(predict * actual)
    TN = np.sum((1 - predict) * (1 - actual))
    FP = np.sum(predict * (1 - actual))
    FN = np.sum((1 - predict) * actual)
    
    precision = TP / (TP + FP + 0.00001)
    recall = TP / (TP + FN + 0.00001)
    
    # Calculate F1 score
    f1 = 2 * precision * recall / (precision + recall + 0.00001)
    
    # Calculate time-wise precision and event-wise recall for Fc1
    time_wise_precision = np.mean(predict[actual == 1] == actual[actual == 1])
    event_wise_recall = np.sum(actual[predict == 1]) / np.sum(actual)
    
    # Calculate Fc1 score
    fc1 = 2 * time_wise_precision * event_wise_recall / (time_wise_precision + event_wise_recall + 0.00001)
    
    try:
        roc_auc = roc_auc_score(actual, predict)
    except:
        roc_auc = 0
    
    return f1, precision, recall, TP, TN, FP, FN, roc_auc, fc1


# the below function is taken from OmniAnomaly code base directly
def adjust_predicts(score, label,
                    threshold=None,
                    pred=None,
                    calc_latency=False):
    """
    Calculate adjusted predict labels using given `score`, `threshold` (or given `pred`) and `label`.
    Args:
        score (np.ndarray): The anomaly score
        label (np.ndarray): The ground-truth label
        threshold (float): The threshold of anomaly score.
            A point is labeled as "anomaly" if its score is lower than the threshold.
        pred (np.ndarray or None): if not None, adjust `pred` and ignore `score` and `threshold`,
        calc_latency (bool):
    Returns:
        np.ndarray: predict labels
    """
    if len(score) != len(label):
        raise ValueError("score and label must have the same length")
    score = np.asarray(score)
    label = np.asarray(label)
    latency = 0
    if pred is None:
        predict = score > threshold
    else:
        predict = pred
    actual = label > 0.1
    anomaly_state = False
    anomaly_count = 0
    for i in range(len(score)):
        if actual[i] and predict[i] and not anomaly_state:
                anomaly_state = True
                anomaly_count += 1
                for j in range(i, 0, -1):
                    if not actual[j]:
                        break
                    else:
                        if not predict[j]:
                            predict[j] = True
                            latency += 1
        elif not actual[i]:
            anomaly_state = False
        if anomaly_state:
            predict[i] = True
    if calc_latency:
        return predict, latency / (anomaly_count + 1e-4)
    else:
        return predict

def adjust_predicts01(score, label, threshold=None, pred=None, window_size=100, anomaly_threshold=100,calc_latency=False):
    """
    Calculate adjusted predict labels using given `score`, `threshold` (or given `pred`).
    Args:
        score (np.ndarray): The anomaly score
        threshold (float): The threshold of anomaly score.
            A point is labeled as "anomaly" if its score is lower than the threshold.
        pred (np.ndarray or None): if not None, adjust `pred` and ignore `score` and `threshold`,
        window_size (int): The size of the sliding window for anomaly detection.
        anomaly_threshold (int): The number of anomalies in the window required to label a point as an anomaly.
    Returns:
        np.ndarray: predict labels
    """
    if pred is None:
        predict = score > threshold
    else:
        predict = pred

    # Initialize the sliding window and the count of anomalies
    window = [0] * window_size
    anomaly_count = 0

    # Iterate over the predicted labels
    for i in range(len(predict)):
        # Update the sliding window and the count of anomalies
        window.pop(0)
        window.append(predict[i])
        anomaly_count = sum(window)

        # If the count of anomalies in the window is greater than the threshold, label the point as an anomaly
        if anomaly_count >= anomaly_threshold:
            predict[i] = 1

    return predict


def calc_seq(score, label, threshold, calc_latency=False):
    """
    Calculate f1 score for a score sequence
    """
    if calc_latency:
        predict, latency = adjust_predicts(score, label, threshold, calc_latency=calc_latency)
        t = list(calc_point2point(predict, label))
        t.append(latency)
        return t
    else:
        predict = adjust_predicts(score, label, threshold, calc_latency=calc_latency)
        return calc_point2point(predict, label)


def bf_search(score, label, start, end=None, step_num=1, display_freq=1, verbose=True):
    """
    Find the best-f1 score by searching best `threshold` in [`start`, `end`).
    Returns:
        list: list for results
        float: the `threshold` for best-f1
    """
    if step_num is None or end is None:
        end = start
        step_num = 1
    search_step, search_range, search_lower_bound = step_num, end - start, start
    if verbose:
        print("search range: ", search_lower_bound, search_lower_bound + search_range)
    threshold = search_lower_bound
    m = (-1., -1., -1.)
    m_t = 0.0
    for i in range(search_step):
        threshold += search_range / float(search_step)
        target = calc_seq(score, label, threshold, calc_latency=True)
        if target[0] > m[0]:
            m_t = threshold
            m = target
        if verbose and i % display_freq == 0:
            print("cur thr: ", threshold, target, m, m_t)
    print(m, m_t)
    return m, m_t


def pot_eval(init_score, score, label, q=1e-5, level=0.02 ,name='None',static=False):
    """
    Run POT method on given score.
    Args:
        init_score (np.ndarray): The data to get init threshold.
            it should be the anomaly score of train set.
        score (np.ndarray): The data to run POT method.
            it should be the anomaly score of test set.
        label:
        q (float): Detection level (risk)
        level (float): Probability associated with the initial threshold t
    Returns:
        dict: pot result dict
    """
    lms = lm[0]
    while True:
        try:
            s = SPOT(q)  # SPOT object
            s.fit(init_score, score)  # data import
            s.initialize(level=lms, min_extrema=False, verbose=False)  # initialization step
        except: lms = lms * 0.999
        else: break
    ret = s.run(dynamic=False)  # run
    # print(len(ret['alarms']))
    # print(len(ret['thresholds']))
    pot_th = np.mean(ret['thresholds']) * lm[1]
    # print("pot_th:"+str(pot_th))
    # pot_th = np.percentile(score, 100 * lm[0])
    # np.percentile(score, 100 * lm[0])
    #pred, p_latency = adjust_predicts(score, label, pot_th, calc_latency=True)
    # pred = adjust_predicts01(score, label, pot_th, calc_latency=True)
    if static:
        pred = score > pot_th
    else:
        # pot_th_array = pot_th * np.ones(score.shape)
        # pred = np.where(score > pot_th_array, 1, 0)
        # guozai = np.load('processed/YL4/guozai_modified.npy')[:,0]
        
        dataset_name = args.dataset  # 假设args.dataset是一个变量，存储了你的数据集名称
        
        # 确保pot_th和score维度匹配
        score = np.asarray(score)
        label = np.asarray(label)
        score_len = len(score)
        label_len = len(label)
        target_len = score_len  # 使用score的长度作为标准
        
        if("YL" in dataset_name and "301" not in dataset_name ):
            try:
                guozai_full = np.load(f'processed/{dataset_name}/guozai_modified.npy')[:,0]
                # 如果guozai长度不匹配，调整到target_len
                if len(guozai_full) != target_len:
                    if len(guozai_full) > target_len:
                        guozai = guozai_full[:target_len]
                    else:
                        # 重复到至少target_len长度
                        repeat_times = (target_len // len(guozai_full)) + 1
                        guozai = np.tile(guozai_full, repeat_times)[:target_len]
                else:
                    guozai = guozai_full
            except Exception as e:
                print(f"  WARNING: Could not load guozai, using zeros: {e}")
                guozai = np.zeros(target_len)
            
            # 确保pot_th是数组且长度匹配score
            if np.isscalar(pot_th):
                pot_th = pot_th * np.ones(target_len)
            elif len(pot_th) != target_len:
                if len(pot_th) > target_len:
                    pot_th = pot_th[:target_len]
                else:
                    pot_th = np.pad(pot_th, (0, target_len - len(pot_th)), mode='edge')
            
            pot_th = pot_th * (1 + guozai * 0.25)
        else:
            # 确保pot_th是数组且长度匹配score
            if np.isscalar(pot_th):
                pot_th = pot_th * np.ones(target_len)
            elif len(pot_th) != target_len:
                if len(pot_th) > target_len:
                    pot_th = pot_th[:target_len]
                else:
                    pot_th = np.pad(pot_th, (0, target_len - len(pot_th)), mode='edge')
            
            # 处理zeros_like，确保长度匹配
            if label_len != target_len:
                zeros_factor = np.zeros(target_len)
            else:
                zeros_factor = np.zeros_like(label)
            pot_th = pot_th * (1 + zeros_factor * 0.25)
        
        # 最终确保pot_th和score长度完全匹配（双重保险）
        if len(pot_th) != score_len:
            if len(pot_th) > score_len:
                pot_th = pot_th[:score_len]
            else:
                pot_th = np.pad(pot_th, (0, score_len - len(pot_th)), mode='edge')
        
        pred = np.where(score > pot_th, 1, 0)
        #print("pot_th:"+str(pot_th.shape))
        #print("score:"+str(score.shape))
        #print("pred:"+str(pred.shape))

    # DEBUG - np.save(f'{debug}.npy', np.array(pred))
    # DEBUG - print(np.argwhere(np.array(pred)))
    p_t = calc_point2point(pred, np.array(label))
    f1pa,f1_curve, k_values = calculate_f1pa_percent_k_auc(label, pred)

    # print('POT result: ', p_t, pot_th, p_latency)
    return {
        'f1': p_t[0],
        'precision': p_t[1],
        'recall': p_t[2],
        'TP': p_t[3],
        'TN': p_t[4],
        'FP': p_t[5],
        'FN': p_t[6],
        'ROC/AUC': p_t[7],
        'fc1': p_t[8],
        'threshold': pot_th,
        'f1k-AUC': f1pa
        # 'pot-latency': p_latency
    }, np.array(pred),f1_curve, k_values



from sklearn.metrics import f1_score
import numpy as np
from scipy.integrate import trapz


def calculate_f1pa_percent_k_auc(y_true, y_pred):
    """
    Calculate the F1PA%K-AUC by computing the F1 scores at different K values and integrating the curve.

    :param y_true: Ground truth labels (0 for normal, 1 for anomaly)
    :param y_pred: Predicted anomaly labels (0 for normal, 1 for anomaly)
    :param point_adjust_thresholds: A list of thresholds for point adjustment
    :return: The F1PA%K-AUC value
    """
    f1_scores = []
    k_values = list(range(101))  # Generates a list of integers from 0 to 100
        # Find anomaly segments in the ground truth
    anomaly_segments = find_anomaly_segments(y_true)
    # Calculate F1 score for each K (point_adjust_threshold)
    for k in k_values:
        # Apply point adjustment based on the threshold
        adjusted_predictions = apply_pa_percent_k(y_pred, y_true, k,anomaly_segments)

        # Calculate the F1 score
        f1 = f1_score(y_true, adjusted_predictions)
        f1_scores.append(f1)

    # print("f1score:")
    # print(len(f1_scores))
    # print(f1_scores)
    # Interpolate the F1 scores to create a smooth curve
    #f1_curve, k_values = interpolate_curve(f1_scores, k_values)

    # Calculate the area under the curve (AUC)
    f1pa_percent_k_auc = trapz(f1_scores, k_values)

    
    # print("f1curve:")
    # print(len(f1_curve))
    # print(f1_curve)
    return f1pa_percent_k_auc,f1_scores, k_values


def apply_pa_percent_k(y_pred, y_true, k,anomaly_segments):
    """
    Apply PA%K adjustment to the predicted labels based on the ground truth and a threshold.

    :param y_pred: Predicted labels (0 for normal, 1 for anomaly)
    :param y_true: Ground truth labels (0 for normal, 1 for anomaly)
    :param k: The PA%K threshold
    :param threshold: The anomaly detection threshold
    :return: The adjusted predictions
    """
    adjusted_predictions = y_pred.copy()

    
    # Apply PA%K to each anomaly segment
    for start, end in anomaly_segments:
        segment_predictions = y_pred[start:end+1]
        segment_true = y_true[start:end+1]
        
        # Calculate the ratio of correctly detected anomalies
        detected_count = np.sum(segment_predictions == segment_true)

        detection_ratio = detected_count / (end - start + 1)
        # print('detection_ratio:'+str(detection_ratio))
        # print('k/100:'+str(k/100))
        # print("")
        # If the ratio is greater than k, adjust the predictions for the segment
        if detection_ratio > (k/100):
            adjusted_predictions[start:end+1] = segment_true
    
    return adjusted_predictions




def find_anomaly_segments(y_true):
    """
    Find anomaly segments in the ground truth labels.

    :param y_true: Ground truth labels (0 for normal, 1 for anomaly)
    :return: List of tuples with start and end indices of anomaly segments
    """
    segments = []
    start = None
    for i, label in enumerate(y_true):
        if label == 1 and start is None:
            start = i
        elif label == 0 and start is not None:
            segments.append((start, i))
            start = None
    return segments

from scipy.interpolate import interp1d

def interpolate_curve(f1_scores, k_values):
    """
    Interpolate a smooth curve through the F1 scores using linear interpolation.

    :param f1_scores: A list or array of F1 scores
    :param k_values: A list or array of corresponding K values
    :return: A tuple containing the interpolated F1 scores and K values
    """
    # Create a linear interpolation function
    f1_interp = interp1d(k_values, f1_scores, kind='linear', fill_value='extrapolate')
    # Generate a new set of K values that are evenly spaced (e.g., 0 to 1 with 100 points)
    new_k_values = np.linspace(0, 1, len(f1_scores) + 1)
    # Apply the interpolation function to the new K values
    new_f1_scores = f1_interp(new_k_values)
    # Return the new interpolated values
    return new_f1_scores, new_k_values
    """
    Interpolate a smooth curve from the given F1 scores and K values.

    :param f1_scores: A list of F1 scores
    :param k_values: A list of corresponding K values
    :return: A smooth curve represented by F1 scores
    """
    # This function would typically use some form of interpolation,
    # such as linear, spline, or another method, to create a smooth curve
    # from the discrete F1 scores and K values.
    # For simplicity, we'll assume a linear interpolation here.
    f1_curve = np.interp(np.linspace(min(k_values), max(k_values), 100), k_values, f1_scores)
    return f1_curve