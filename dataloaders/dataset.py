import os
import re
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

class asd(Dataset):
    def __init__(self, feature_root, pheno_root, target_len=140):
        self.samples = []
        if not os.path.exists(pheno_root): return
        df = pd.read_csv(pheno_root)
        df.columns = [c.strip() for c in df.columns]
        for subj in os.listdir(feature_root):
            if subj.endswith("1D"):
                subj_path = os.path.join(feature_root, subj)
                site=subj.split("_")[0].upper()
                if site in ['UCLA','UM','LEUVEN']: 
                    site=subj.split("_")[0]+"_"+subj.split("_")[1]
                elif site in ['MAXMUN','OLIN','SBL','STANFORD']: 
                    continue
                
                patid=int(subj.split("_")[-3])
                search = df[ (df['SITE_ID']== site) & (df['SUB_ID'] == patid) ]
                if not search.empty:
                    yrs = float(search['AGE_AT_SCAN'].values[0])
                    if yrs <= 30:
                        dx_val = int(search['DX_GROUP'].values[0])
                        label = 0 if dx_val == 2 else 1
                        self.samples.append((subj_path, label))
                        
    def __len__(self): return len(self.samples)
    
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            df = pd.read_csv(path, sep=r'\s+')
            parsed_cols = [(int(re.findall(r'\d+', str(c))[-1]), c) for c in df.columns[0:] if re.findall(r'\d+', str(c))]
            parsed_cols.sort(key=lambda x: x[0])
            sorted_cols = [x[1] for x in parsed_cols]
            data = df[sorted_cols].values.astype(np.float32) if sorted_cols else df.iloc[:, :111].values.astype(np.float32)
        except:
            dummy_x = torch.zeros(111, 111)
            dummy_l = torch.eye(111)
            return dummy_x, dummy_l, dummy_l, dummy_l, dummy_l, torch.tensor(label, dtype=torch.long), path

        X_ts = data.T
        with np.errstate(divide='ignore', invalid='ignore'): 
            R = np.corrcoef(X_ts)
        R = np.nan_to_num(R)

        A_pos = np.maximum(R, 0)
        A_neg = np.maximum(-R, 0)

        def get_laplacian(A, mode='smooth'):
            np.fill_diagonal(A, 0)
            D = np.sum(A, axis=1) + 1e-6
            D_inv_sqrt = np.diag(1.0 / np.sqrt(D))
            A_norm = D_inv_sqrt @ A @ D_inv_sqrt
            if mode == 'smooth': return torch.from_numpy(np.eye(111) + A_norm).float()
            elif mode == 'diff': return torch.from_numpy(np.eye(111) - A_norm).float()

        L_pos_smooth = get_laplacian(A_pos.copy(), mode='smooth')
        L_neg_smooth = get_laplacian(A_neg.copy(), mode='smooth')
        L_pos_diff   = get_laplacian(A_pos.copy(), mode='diff')
        L_neg_diff   = get_laplacian(A_neg.copy(), mode='diff')

        X_init = torch.from_numpy(R).float()
        return X_init, L_pos_smooth, L_neg_smooth, L_pos_diff, L_neg_diff, torch.tensor(label, dtype=torch.long), path

class adhd(Dataset):
    def __init__(self, feature_root, pheno_root, sites, target_len=140):
        self.samples = []
        for site_name, site_code in sites.items():
            csv_path = os.path.join(pheno_root, site_name, f"{site_name}_phenotypic.csv")
            if not os.path.exists(csv_path): continue
            try:
                df = pd.read_csv(csv_path)
                df.columns = [c.strip() for c in df.columns]
                id_col = 'ScanDir' if 'ScanDir' in df.columns else 'ScanDir ID'
                id_to_label = {}
                for _, row in df.iterrows():
                    try:
                        sub_id = int(row[id_col])
                        dx_val = int(row['DX'])
                        yrs = float(row['Age'])
                        if yrs <= 30: 
                            id_to_label[sub_id] = 0 if dx_val == 0 else 1
                    except: continue
            except: continue
            
            site_feat_dir = os.path.join(feature_root, site_name)
            if not os.path.exists(site_feat_dir): continue
            for root, dirs, files in os.walk(site_feat_dir):
                folder_name = os.path.basename(root)
                try: folder_id = int(folder_name)
                except: continue
                if folder_id in id_to_label:
                    for file in files:
                        if file.startswith("sfnwmrda") and file.endswith("1D"):
                            self.samples.append((os.path.join(root, file), id_to_label[folder_id]))
                            break
                            
    def __len__(self): return len(self.samples)
    
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            df = pd.read_csv(path, sep=r'\s+')
            parsed_cols = [(int(re.findall(r'\d+', str(c))[-1]), c) for c in df.columns[2:] if re.findall(r'\d+', str(c))]
            parsed_cols.sort(key=lambda x: x[0])
            sorted_cols = [x[1] for x in parsed_cols]
            data = df[sorted_cols].values.astype(np.float32) if sorted_cols else df.iloc[:, :111].values.astype(np.float32)
        except:
            dummy_x = torch.zeros(111, 111)
            dummy_l = torch.eye(111)
            return dummy_x, dummy_l, dummy_l, dummy_l, dummy_l, torch.tensor(label, dtype=torch.long), path
            
        X_ts = data.T
        with np.errstate(divide='ignore', invalid='ignore'): 
            R = np.corrcoef(X_ts)
        R = np.nan_to_num(R)
        
        A_pos = np.maximum(R, 0)
        A_neg = np.maximum(-R, 0)
        
        def get_laplacian(A, mode='smooth'):
            np.fill_diagonal(A, 0)
            D = np.sum(A, axis=1) + 1e-6
            D_inv_sqrt = np.diag(1.0 / np.sqrt(D))
            A_norm = D_inv_sqrt @ A @ D_inv_sqrt
            if mode == 'smooth': return torch.from_numpy(np.eye(111) + A_norm).float()
            elif mode == 'diff': return torch.from_numpy(np.eye(111) - A_norm).float()
            
        L_pos_smooth = get_laplacian(A_pos.copy(), mode='smooth')
        L_neg_smooth = get_laplacian(A_neg.copy(), mode='smooth')
        L_pos_diff   = get_laplacian(A_pos.copy(), mode='diff')
        L_neg_diff   = get_laplacian(A_neg.copy(), mode='diff')
        
        X_init = torch.from_numpy(R).float()
        return X_init, L_pos_smooth, L_neg_smooth, L_pos_diff, L_neg_diff, torch.tensor(label, dtype=torch.long), path