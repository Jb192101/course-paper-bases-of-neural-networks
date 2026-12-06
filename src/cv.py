import time
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold

def _rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def run_cv(model, X, y_log, n_splits=5, shuffle=True, random_state=42):
    kf = KFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    oof = np.zeros(len(X))
    rmses_log, rmses_usd, times = [], [], []
    
    X = X.reset_index(drop=True)
    y_log = y_log.reset_index(drop=True)
    
    for tr_idx, va_idx in kf.split(X):
        t0 = time.time()
        m = clone(model)
        m.fit(X.iloc[tr_idx], y_log.iloc[tr_idx])
        pred = m.predict(X.iloc[va_idx])
        oof[va_idx] = pred
        
        rmses_log.append(_rmse(y_log.iloc[va_idx].values, pred))
        rmses_usd.append(_rmse(np.expm1(y_log.iloc[va_idx].values), np.expm1(pred)))
        times.append(time.time() - t0)
        
    return {
        "oof_preds": oof,
        "rmse_log_mean": float(np.mean(rmses_log)),
        "rmse_log_std": float(np.std(rmses_log)),
        "rmse_usd_mean": float(np.mean(rmses_usd)),
        "rmse_usd_std": float(np.std(rmses_usd)),
        "fold_times": times,
    }