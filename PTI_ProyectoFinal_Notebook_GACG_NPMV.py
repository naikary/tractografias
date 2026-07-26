#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Converted from Jupyter Notebook: notebook.ipynb
Conversion Date: 2025-12-06T03:41:35.561Z
"""

import os
import glob

def build_subjects_data(split_root):
    """
    Dada una ruta busca carpetas de train/, valid/ o test/
    para buscar las subcarpetas de los sujetos con sus archivos
    .tck/.tck, sh y mask.
    """
    subjects = sorted(
        d for d in glob.glob(os.path.join(split_root, "*"))
        if os.path.isdir(d)
    )

    subjects_data = {}

    print("\nSplit:", split_root)
    print("Sujetos encontrados:", len(subjects))

    for subj_dir in subjects:
        subj_id = os.path.basename(subj_dir)
        print("\nCarpeta sujeto:", subj_id)

        # Volumen SH
        sh_candidates = glob.glob(os.path.join(subj_dir, "*sh.nii.gz"))
        if not sh_candidates:
            print("SH no encontrado, se omite sujeto")
            continue
        sh_path = sh_candidates[0]
        

        # .trk para ISMRM, si es con datos de TractoInferno hacer cambio a .trk 
        trk_paths = glob.glob(os.path.join(subj_dir, "*.tck"))
        if not trk_paths:
            #subcarpetas
            trk_paths = glob.glob(os.path.join(subj_dir, "**", "*.tck"), recursive=True)

        if not trk_paths:
            print(" Tractos no encontrados, se omite sujeto")
            continue

        print("  Tractos:", len(trk_paths))


        # MÁSCARA WM
        wm_candidates = glob.glob(os.path.join(subj_dir, "*wm.nii.gz"))
        if wm_candidates:
            mask_path = wm_candidates[0]
            print("Mask: True")
        else:
            mask_path = None
            print("Mask: False")

        
        subjects_data[subj_id] = {
            "sh": sh_path,
            "trk_list": sorted(trk_paths),
            "mask": mask_path,
        }

    return subjects_data


#Ruta donde se busca los datos de train/test
BASE_ROOT  = r"C:/Users/gilbe/OneDrive/Escritorio/CIMAT/Tesis/Datos/run"
TRAIN_ROOT = os.path.join(BASE_ROOT, "train")
VALID_ROOT = os.path.join(BASE_ROOT, "valid")
TEST_ROOT  = os.path.join(BASE_ROOT, "test")

train_subjects_data = build_subjects_data(TRAIN_ROOT)
valid_subjects_data = build_subjects_data(VALID_ROOT)
test_subjects_data  = build_subjects_data(TEST_ROOT)


#Características de la GPU utilizada localmente
!nvidia-smi

import numpy as np
import nibabel as nib
from nibabel.streamlines import load as load_trk
import random

#Carga archivo de SH para obtener sus valores
def load_sh_volume(sh_path):
    img = nib.load(sh_path)
    sh = img.get_fdata().astype(np.float32)   # (X,Y,Z,28)
    affine = img.affine
    inv_affine = np.linalg.inv(affine)
    return sh, affine, inv_affine


#Carga máscara binaria del cerebro
def load_mask(mask_path, volumen_sh=None):    
    img = nib.load(mask_path)
    mask = img.get_fdata()

    if mask.ndim == 4:
        mask = mask[..., 0]

    mask = (mask > 0.5).astype(np.uint8)

    return mask



def tck_to_voxel(p_world, inv_affine_sh):
    
    p_voxel = nib.affines.apply_affine(inv_affine_sh, p_world)
    return np.round(p_voxel).astype(int)




def volumenes_trk_sh(trk_path, volumen_sh, inv_affine_sh, max_vols=None):
    """
    Extrae como máximo `max_vols` volúmenes locales SH (3x3x3x28)
    y sus direcciones unitarias, a partir de un .trk (.tck para ISMRM) y del Volumen SH.
    """
    # cargar .trk: streamlines en mundo (mm)
    obj = nib.streamlines.load(trk_path)
    streamlines = obj.streamlines

    X, Y, Z, C = volumen_sh.shape  # C = 28
    r = 1                          # vecindad 3x3x3

    vols_locales = []
    dirs = []

    for sl in streamlines:
        sl = np.asarray(sl, dtype=np.float32)
        if sl.shape[0] < 2:
            continue

        for i in range(len(sl) - 1):
            # cortar el máximo
            if max_vols is not None and len(vols_locales) >= max_vols:
                break

            p = sl[i]
            q = sl[i+1]

            d = q - p
            n = np.linalg.norm(d)
            if n < 1e-6:
                continue
            u = d / n  # dirección unitaria 

            # mundo -> voxel SH
            ix, iy, iz = tck_to_voxel(p, inv_affine_sh)

            # fuera del volumen SH
            if (ix - r < 0 or iy - r < 0 or iz - r < 0 or
                ix + r >= X or iy + r >= Y or iz + r >= Z):
                continue

            # Volumen Local SH: (3,3,3,28)
            vol = volumen_sh[ix-r:ix+r+1,
                             iy-r:iy+r+1,
                             iz-r:iz+r+1, :]

            # reordenar a (28,3,3,3)
            vol = np.transpose(vol, (3, 0, 1, 2))

            vols_locales.append(vol.astype(np.float32))
            dirs.append(u.astype(np.float32))

        if max_vols is not None and len(vols_locales) >= max_vols:
            break

    if not vols_locales:
        return None, None

    vols_locales = np.stack(vols_locales, axis=0) 
    dirs        = np.stack(dirs,        axis=0)    
    return vols_locales, dirs




VOLS_SUBJECT = 1000000      # total de vecindades por sujeto
MIN_PER_BUNDLE = 1000       # mínimo deseado por bundle 

train_vols = []
train_dirs = []

for subj_id, info in train_subjects_data.items():
    print("\nSujeto:", subj_id)
    sh_path = info["sh"]
    trk_list = list(info["trk_list"])

    # cargar Volumen SH
    sh, affine, inv_affine = load_sh_volume(sh_path)

    
    # 1) contar streamlines por archivo para ponderar
    # se busca darle prioridad a los bundles con mayor número de streamlines
    stream_counts = []
    for p in trk_list:
        obj = nib.streamlines.load(p)
        n_sl = len(obj.streamlines)
        stream_counts.append(max(1, n_sl))  # evita ceros
    total_streams = float(sum(stream_counts))
    n_trk = len(trk_list)


    # 2) asignar cuota de vecindades por bundle
    if VOLS_SUBJECT is not None:
        # mínimo garantizado
        if VOLS_SUBJECT >= MIN_PER_BUNDLE * n_trk:
            base = MIN_PER_BUNDLE
        else:
            base = max(1, VOLS_SUBJECT // n_trk)

        remaining = max(0, VOLS_SUBJECT - base * n_trk)

        quotas = []
        for cnt in stream_counts:
            if total_streams > 0 and remaining > 0:
                extra = int(remaining * (cnt / total_streams))
            else:
                extra = 0
            quotas.append(base + extra)
    else:
        # sin límite global -> toma todo
        quotas = [None] * n_trk

    subj_vols = []
    subj_dirs = []
    total_subj = 0

    vols_por_trk = []


    # 3) recorrer bundles con su cuota asignada
    for trk_path, cuota, n_sl in zip(trk_list, quotas, stream_counts):
        if VOLS_SUBJECT is not None and total_subj >= VOLS_SUBJECT:
            break


        if VOLS_SUBJECT is None:
            max_vols_trk = cuota   # None -> sin límite
        else:
            faltan = VOLS_SUBJECT - total_subj
            max_vols_trk = min(cuota, faltan)

        P, D = volumenes_trk_sh(trk_path, sh, inv_affine, max_vols_trk)
        if P is None:
            vols_por_trk.append(0)
            continue

        subj_vols.append(P)
        subj_dirs.append(D)
        total_subj += P.shape[0]
        vols_por_trk.append(P.shape[0])
        print(f"  {os.path.basename(trk_path)}")
        

    if not subj_vols:
        print("  [Sin volúmenes en este sujeto]")
        continue

    # concatenar lo recolectado del sujeto
    P = np.concatenate(subj_vols, axis=0) 
    D = np.concatenate(subj_dirs, axis=0)  

    # recortar al máximo por sujeto
    if VOLS_SUBJECT is not None and P.shape[0] > VOLS_SUBJECT:
        idx = np.random.choice(P.shape[0], VOLS_SUBJECT, replace=False)
        P = P[idx]
        D = D[idx]

    print("  Vecindades por Tracto:", vols_por_trk)
    print("  Vecindades totales de este sujeto:", P.shape[0])

    train_vols.append(P)
    train_dirs.append(D)

# arrays de entrenamiento 
vols_train_np = np.concatenate(train_vols, axis=0)  
dirs_train_np = np.concatenate(train_dirs, axis=0)  

print("\nTotal vecindades:", vols_train_np.shape[0])


import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

class VolDirDataset(Dataset):
    def __init__(self, vols_np, dirs_np):
        self.p = torch.from_numpy(vols_np)  
        self.d = torch.from_numpy(dirs_np)     

    def __len__(self):
        return self.p.shape[0]

    def __getitem__(self, idx):
        return self.p[idx], self.d[idx]

#función de perdida
def direction_loss(pred_raw, target):
    pred   = pred_raw / (pred_raw.norm(dim=1, keepdim=True) + 1e-8)
    target = target   / (target.norm(dim=1, keepdim=True) + 1e-8)
    cos_sim = (pred * target).sum(dim=1)
    return 1 - cos_sim.mean()


import torch.nn.functional as F

# ResNet 3D #
class ResidualBlock3D(nn.Module):
    def __init__(self, in_c, out_c, stride=1, p_drop=0.1):
        super().__init__()

        self.conv1 = nn.Conv3d(in_c, out_c, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm3d(out_c)

        self.conv2 = nn.Conv3d(out_c, out_c, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm3d(out_c)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_c)
            )

        self.dropout = nn.Dropout3d(p_drop)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = torch.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += self.shortcut(x)
        out = torch.relu(out)
        return out



class ResNet3D(nn.Module):
    def __init__(self, in_channels=28, p_drop=0.3):
        super().__init__()

        # Bloque inicial
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True)
        )

        # Bloques residuales
        self.block1 = ResidualBlock3D(64, 64, stride=1, p_drop=p_drop)
        self.block2 = ResidualBlock3D(64, 128, stride=2, p_drop=p_drop)

        # Pool final
        self.pool = nn.AdaptiveAvgPool3d(1)

        self.fc = nn.Linear(128, 3)

    def forward(self, x):
        out = self.stem(x)

        out = self.block1(out)
        out = self.block2(out)

        out = self.pool(out).flatten(1)

        out = self.fc(out)

        out = torch.nn.functional.normalize(out, dim=1)
        return out


#CUDA para acelerar entrenamiento y generación de tractogafía
import torch
print("CUDA disponible:", torch.cuda.is_available())


if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
else:
    print("No hay GPU visible para PyTorch")


import time

#Parámetros de entrenamiento
BATCH_SIZE = 64
EPOCHS = 10
LR = 1e-3
DROPOUT = 0.1

#cargar datos de entrenammiento 
train_dataset = VolDirDataset(vols_train_np, dirs_train_np)
train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

model = ResNet3D(in_channels=28, p_drop=DROPOUT).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

t0_total = time.time()

model.train()
for epoch in range(EPOCHS):
    
    t0_epoch = time.time()
    
    running_loss = 0.0
    for vols, targets in train_loader:
        vols = vols.to(device)
        targets = targets.to(device)

        preds = model(vols)
        loss = direction_loss(preds, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * vols.size(0)

    epoch_loss = running_loss / len(train_dataset)

    t_epoch = time.time() - t0_epoch 
    print(f"Epoch {epoch+1}/{EPOCHS} | loss = {epoch_loss:.4f} | tiempo = {t_epoch:.2f}s")

    #ruta para guardar el modelo entrenado en la última época
    torch.save(model.state_dict(), 
                r"C:/Users/gilbe/OneDrive/Escritorio/CIMAT/Tesis/Datos/run/model.pth") 

t_total = time.time() - t0_total
print(f"\nTiempo total de entrenamiento: {t_total/60:.2f} minutos")

from nibabel.streamlines import Tractogram, save

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

#Ruta para cargar el modelo previamente guardado y guardar el resultado final (tractografía generada)
MODEL_PATH =r"C:/Users/gilbe/OneDrive/Escritorio/CIMAT/Tesis/Datos/run/model.pth"  
path_final = r"C:/Users/gilbe/OneDrive/Escritorio/CIMAT/Tesis/Datos/run"
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()


import numpy as np
import nibabel as nib

def compute_tdi_from_gt(trk_list, mask_vol, inv_affine_sh):
    """
    tdi (track density imaging): toma los .trk de referencia del sujeto
    y cuenta el número de streamlines únicos por voxel, esto para tener una medida
    de la densidad y dar una mayor probabilidad de generar semillas en zonas
    de alta densidad. (Funciona y con pruebas hechas pero aún no estaba implementado 
    en el código al momento de crear el reporte, previamente se generaban semillas de 
    manera aleatoria y uniforme en la máscara) 
    """
    X, Y, Z = mask_vol.shape
    tdi = np.zeros((X, Y, Z), dtype=np.float32)

    for trk_path in trk_list:
        obj = nib.streamlines.load(trk_path)
        for sl in obj.streamlines:
            pts = np.asarray(sl)             
            vox = nib.affines.apply_affine(inv_affine_sh, pts)
            ijk = np.round(vox).astype(int)

            # filtrar dentro del volumen
            inside = (
                (ijk[:, 0] >= 0) & (ijk[:, 0] < X) &
                (ijk[:, 1] >= 0) & (ijk[:, 1] < Y) &
                (ijk[:, 2] >= 0) & (ijk[:, 2] < Z)
            )
            ijk = ijk[inside]

            # conteo único por streamline
            ijk = np.unique(ijk, axis=0)

            for x, y, z in ijk:
                if mask_vol[x, y, z] > 0:      # solo materia blanca (WM==1)
                    tdi[x, y, z] += 1.0

    return tdi


def generar_seeds_wm(mask_vol, affine_sh, tdi, max_seeds, rng=None):
    """
    Genera semillas en coordenadas mundo usando exclusivamente
    voxeles donde mask_vol > 0 y tdi > 0.
    """

    if rng is None:
        rng = np.random.default_rng()

    # Voxeles válidos: solo WM con densidad > 0
    valid_mask = (mask_vol > 0) & (tdi > 0)
    wm_coords = np.argwhere(valid_mask)

    if wm_coords.size == 0:
        # No genera semilla
        return np.empty((0, 3), dtype=np.float32)

    # Pesos TDI solo en los voxeles válidos 
    weights = tdi[valid_mask].astype(np.float64)

    # Normalizar a distribución de probabilidad
    weights_sum = weights.sum()
    if weights_sum == 0:
        # no se definen pesos y se generan uniformemente (opcional y como era la implementación 
        #del código para obtener los resultados del reporte) 
        weights = None
    else:
        weights /= weights_sum #pesos al generar semillas

    # Muestreo ponderado 
    n_seeds = min(max_seeds, wm_coords.shape[0])
    idx = rng.choice(
        wm_coords.shape[0],
        size=n_seeds,
        replace=True,      # permite muestreo que refleje densidad
        p=weights
    )

    # Convertir voxeles a coordenadas mundo
    vox_sel = wm_coords[idx].astype(np.float32) + 0.5
    seeds_world = nib.affines.apply_affine(affine_sh, vox_sel)

    return seeds_world


def extraer_vecindad_3x3x3(volumen_sh_torch, ix, iy, iz, r=1):
    """
    Dado un punto extrae la vecindad de 3x3x3 alrededor 
    del vóxel correspondiente
    """
    X, Y, Z, _ = volumen_sh_torch.shape

    if (ix - r < 0 or iy - r < 0 or iz - r < 0 or
        ix + r >= X or iy + r >= Y or iz + r >= Z):
        return None

    x0, x1 = ix - r, ix + r + 1
    y0, y1 = iy - r, iy + r + 1
    z0, z1 = iz - r, iz + r + 1

    # (3,3,3,28)
    patch = volumen_sh_torch[x0:x1, y0:y1, z0:z1]  
    if patch.shape[:3] != (2*r+1, 2*r+1, 2*r+1):
        return None

    # (1,28,3,3,3)
    patch = patch.permute(3, 0, 1, 2).unsqueeze(0).contiguous()
    return patch


def verificar_seeds(seeds_world, inv_affine_sh, mask_vol):
    """
    Las semillas generadas son verificads se encuentren
    dentro del volumen de SH del cerebro y de WM
    """
    X, Y, Z = mask_vol.shape

    vox = nib.affines.apply_affine(inv_affine_sh, seeds_world)
    vox = np.round(vox).astype(int)

    dentro_vol = (
        (vox[:, 0] >= 0) & (vox[:, 0] < X) &
        (vox[:, 1] >= 0) & (vox[:, 1] < Y) &
        (vox[:, 2] >= 0) & (vox[:, 2] < Z)
    )

    vox_in = vox[dentro_vol]
    seeds_in = seeds_world[dentro_vol]

    wm_flags = np.zeros(len(seeds_in), dtype=bool)
    for i, (ix, iy, iz) in enumerate(vox_in):
        wm_flags[i] = (mask_vol[ix, iy, iz] != 0)

    print("Total seeds:", seeds_world.shape[0])
    print("  Dentro del volumen SH:", seeds_in.shape[0])
    print("  Dentro de WM:", wm_flags.sum())


import math

def track_desde_semilla(
        model,
        volumen_sh,      
        inv_affine_sh,
        mask_vol,
        seed_p_world,
        step_size=1.0,
        max_steps=200,
        device=None):
    """
    Dado una semilla generada genera streamline hasta
    cumplir una condición de paro:
    - longitud máxima de 200 mm
    - siguiente punto fuera de WM o volumen de SH
    - ángulo > a 45°
    - semilla generada fuera de los bordes definidos

    streamlines se consideran válidos solo si alcanzan 
    un mínimo de 10 pasos sin razón de corte

    streamlines completos son aquellos que no llegaron 
    a una razón de corte y simplemente llegaron al máximo 
    de pasos definido (step_size=1.0, máximo de pasos posible
    igual a 200 para una longitud máxima de 200 mm)
    """

    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)

    assert isinstance(volumen_sh, torch.Tensor), "volumen_sh debe ser tensor"
    assert volumen_sh.device == device, "volumen_sh debe estar en el mismo device que el modelo"

    X, Y, Z, _ = volumen_sh.shape
    r = 1  # 3x3x3
    razon_fin = "ok"

    puntos = [np.asarray(seed_p_world, dtype=np.float32)]

    cos_max = math.cos(math.radians(45.0))  # umbral de corte angular

    alpha_smooth = 0.5 
    
    with torch.no_grad():
        for _ in range(max_steps):
            p = puntos[-1]

            # mundo a voxel
            v = nib.affines.apply_affine(inv_affine_sh, p)
            ix, iy, iz = np.round(v).astype(int)

            # chequeo volumétrico
            if not (0 <= ix < X and 0 <= iy < Y and 0 <= iz < Z):
                razon_fin = "fuera_vol"
                break

            if mask_vol[ix, iy, iz] == 0:
                razon_fin = "fuera_WM"
                break

            # vecindad 3x3x3 en GPU
            vol_patch = extraer_vecindad_3x3x3(volumen_sh, ix, iy, iz, r=r)
            if vol_patch is None:
                razon_fin = "sin_vecindad"
                break

            # predicción de dirección nueva
            dir_pred = model(vol_patch).detach()  
            d = dir_pred[0].cpu().numpy().astype(np.float32)

            n = np.linalg.norm(d)
            if n < 1e-6:
                razon_fin = "dir_corta"
                break

            u = d / n  

             # si ya hay al menos dos puntos, tomar dirección previa
            if len(puntos) >= 2:
                v_prev = puntos[-1] - puntos[-2]
                norm_prev = np.linalg.norm(v_prev)

                if norm_prev > 1e-6:
                    u_prev = v_prev / norm_prev

                    # forzar que la dirección predicha apunte hacia adelante
                    if np.dot(u, u_prev) < 0.0:
                        u = -u

                    # 2) suavizado con la dirección previa
                    u_smooth = (1.0 - alpha_smooth) * u_prev + alpha_smooth * u
                    norm_smooth = np.linalg.norm(u_smooth)
                    if norm_smooth > 1e-6:
                        u = u_smooth / norm_smooth
                    
            
            # siguiente punto de streamline generado
            p_new = p + step_size * u

            # comprobar nuevo punto
            v_new = nib.affines.apply_affine(inv_affine_sh, p_new)
            ix_new, iy_new, iz_new = np.round(v_new).astype(int)

            if not (0 <= ix_new < X and 0 <= iy_new < Y and 0 <= iz_new < Z):
                razon_fin = "nuevo_fuera_vol"
                break

            if mask_vol[ix_new, iy_new, iz_new] == 0:
                razon_fin = "nuevo_fuera_WM"
                break

            # corte por ángulo mayor a 45° entre puntos seguidos de streamline
            if len(puntos) >= 2:
                v_prev = puntos[-1] - puntos[-2]
                v_step = p_new - puntos[-1]

                norm_prev = np.linalg.norm(v_prev)
                norm_step = np.linalg.norm(v_step)

                if norm_prev > 1e-6 and norm_step > 1e-6:
                    cosang = float(np.dot(v_prev, v_step) / (norm_prev * norm_step))
                    cosang = max(-1.0, min(1.0, cosang))
                    if cosang < cos_max:
                        razon_fin = "angulo>45"
                        break

            puntos.append(p_new)

    if len(puntos) < 10:
        return None, razon_fin

    return np.stack(puntos, axis=0), razon_fin



from nibabel.streamlines import TckFile

def generar_tractografia_sujeto(model, subj_id, info,
                                max_semillas=1000,
                                step_size=1.0, max_steps=200,
                                device="cuda",
                                out_dir="./tracto_pred"):
     """
     Proceso completo de generación de tractografía
     - Toma TDI a partir de los .trk de referencia del sujeto
     - genera semillas correspondientes
     - genera streamlines hasta llegar a razón de corte
     - retorna razones de corte de todas las semillas
     - guarda streamlines generados en un .tck para su visualización en MRTrix
     """
    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)

    # volumen SH y máscara
    volumen_sh_np, affine_sh, inv_affine_sh = load_sh_volume(info["sh"])

    if info.get("mask") is not None:
        mask_vol = load_mask(info["mask"], volumen_sh_np)
    else:
        mask_vol = np.ones(volumen_sh_np.shape[:3], dtype=np.uint8)


    trk_list = info.get("trk_list",[])
    
    # TDI a partir del GT
    tdi = compute_tdi_from_gt(trk_list, mask_vol, inv_affine_sh)

    
    # seeds dentro de la WM
    seeds_world = generar_seeds_wm(mask_vol, affine_sh, tdi, max_semillas)
    verificar_seeds(seeds_world, inv_affine_sh, mask_vol)
    
    if seeds_world.shape[0] == 0:
        print(f"[{subj_id}] Sin seeds en WM.")
        return [], volumen_sh_np, affine_sh, inv_affine_sh

    # mover volumen SH a GPU
    volumen_sh_torch = torch.from_numpy(volumen_sh_np).to(device=device,dtype=torch.float32, non_blocking=True)

    # modelo en eval y en device
    model = model.to(device)
    model.eval()

    streamlines_pred = []
    razones = {}
    
    for seed in seeds_world:
        streamline, razon = track_desde_semilla(
            model=model,
            volumen_sh=volumen_sh_torch,
            inv_affine_sh=inv_affine_sh,
            mask_vol=mask_vol,
            seed_p_world=seed,
            step_size=step_size,
            max_steps=max_steps,
            device=device
        )

        if razon not in razones:
            razones[razon] = 0
        razones[razon] += 1
    
        if streamline is not None:
            streamlines_pred.append(streamline)
    
    print("Resumen razones de corte:")
    for k, v in razones.items():
        print(f"  {k}: {v}")
    print("Streamlines generadas:", len(streamlines_pred))

    
    if streamline is not None:
        streamlines_pred.append(streamline)

    if not streamlines_pred:
        print(f"[{subj_id}] No se generó ninguna streamline válida.")
        return [], volumen_sh_np, affine_sh, inv_affine_sh

    # 1) tractograma con puntos en mundo (mm)
    tractogram = Tractogram(
        streamlines_pred,              # lista de (Ni,3)
        affine_to_rasmm=np.eye(4)      # identidad
    )

    # 2) empaquetar como TCK y fijar mrtrix_transform al affine del SH
    tck_file = TckFile(tractogram)
    tck_file.header["mrtrix_transform"] = affine_sh.astype("float32")

    # 3) guardar .tck
    os.makedirs(out_dir, exist_ok=True)
    out_tck = os.path.join(out_dir, f"{subj_id}_pred.tck")
    nib.streamlines.save(tck_file, out_tck)
    print(f"[{subj_id}] tractografía predicha guardada en: {out_tck}")

    # Comprobación rápida de puntos dentro del volumen SH
    obj = nib.streamlines.load(out_tck)
    pts = np.concatenate([np.asarray(streamline) for streamline in obj.streamlines], axis=0)
    vox = nib.affines.apply_affine(inv_affine_sh, pts)
    vox = np.round(vox).astype(int)

    X, Y, Z = volumen_sh_np.shape[:3]
    inside = (
        (vox[:, 0] >= 0) & (vox[:, 0] < X) &
        (vox[:, 1] >= 0) & (vox[:, 1] < Y) &
        (vox[:, 2] >= 0) & (vox[:, 2] < Z)
    )
    print(f"[{subj_id}] Puntos dentro del volumen SH: {inside.sum()} de {len(pts)}")

    return streamlines_pred, volumen_sh_np, affine_sh, inv_affine_sh



def resample_streamline(sl, n_points=20):
    """
    - toma una muestra de m streamlines generadas y m del GT 
    para ser comparadas. 
    - reconstruye streamline en n puntos equidistantes y mide distancia
    euclidiana entre streamline generada y GT para evaluar precisión
    """
    sl = np.asarray(sl, dtype=np.float32)
    if sl.shape[0] == 0:
        return np.zeros((n_points, 3), dtype=np.float32)

    # longitudes acumuladas
    diffs = np.diff(sl, axis=0)
    seg_l = np.linalg.norm(diffs, axis=1)
    cum_l = np.concatenate([[0.0], np.cumsum(seg_l)])
    if cum_l[-1] < 1e-6:
        return np.repeat(sl[0:1, :], n_points, axis=0)

    target = np.linspace(0, cum_l[-1], n_points)
    resampled = np.zeros((n_points, 3), dtype=np.float32)
    j = 0
    for i, t in enumerate(target):
        while j < len(cum_l) - 1 and cum_l[j + 1] < t:
            j += 1
        if j == len(cum_l) - 1:
            resampled[i] = sl[-1]
        else:
            t0, t1 = cum_l[j], cum_l[j + 1]
            if t1 - t0 < 1e-6:
                alpha = 0.0
            else:
                alpha = (t - t0) / (t1 - t0)
            resampled[i] = sl[j] * (1 - alpha) + sl[j + 1] * alpha
    return resampled


def direct_flip_distance(sl1, sl2, n_points=20):
    """
    Distancia media punto a punto entre dos streamlines,
    considerando dirección inversa.
    """
    p = resample_streamline(sl1, n_points)
    q = resample_streamline(sl2, n_points)

    # directo
    d_direct = np.linalg.norm(p - q, axis=1).mean()

    # inverso
    q_flip = q[::-1, :]
    d_flip = np.linalg.norm(p - q_flip, axis=1).mean()

    return min(d_direct, d_flip)


def mean_direct_flip_distance(streamlines_pred, streamlines_gt,
                              n_points=20, max_pairs=3000,
                              rng=np.random):
    """
    Métrica global:
      Para un subconjunto de streamlines generados y GT,
      calcula la distancia mínima (DFD) de cada una a la otra
      en ambos sentidos, y promedia.
    """
    if len(streamlines_pred) == 0 or len(streamlines_gt) == 0:
        return np.nan, np.nan, np.nan

    # limitar número de fibras
    n_pred = min(len(streamlines_pred), max_pairs)
    n_gt   = min(len(streamlines_gt),   max_pairs)

    idx_pred = rng.choice(len(streamlines_pred), n_pred, replace=False)
    idx_gt   = rng.choice(len(streamlines_gt),   n_gt,   replace=False)

    subs_pred = [streamlines_pred[i] for i in idx_pred]
    subs_gt   = [streamlines_gt[i]   for i in idx_gt]

    # PRED -> GT
    d_pred_to_gt = []
    for sl_p in subs_pred:
        best = np.inf
        for sl_g in subs_gt:
            d = direct_flip_distance(sl_p, sl_g, n_points=n_points)
            if d < best:
                best = d
        d_pred_to_gt.append(best)
    d_pred_to_gt = float(np.mean(d_pred_to_gt))

    # GT -> PRED
    d_gt_to_pred = []
    for sl_g in subs_gt:
        best = np.inf
        for sl_p in subs_pred:
            d = direct_flip_distance(sl_g, sl_p, n_points=n_points)
            if d < best:
                best = d
        d_gt_to_pred.append(best)
    d_gt_to_pred = float(np.mean(d_gt_to_pred))

    d_sym = 0.5 * (d_pred_to_gt + d_gt_to_pred)

    return d_pred_to_gt, d_gt_to_pred, d_sym


def evaluar_sujeto_test(model, subj_id, info,
                        max_semillas=1000,
                        step_size=1.0, max_steps=150,
                        device="cuda",
                        out_dir=None):

    if out_dir is None:
        out_dir = SAVE_DIR

    # Generar tractografía predicha
    print(f"[{subj_id}] [1] Generando tractografía predicha")
    streamlines_pred, volumen_sh, affine_sh, inv_affine_sh = generar_tractografia_sujeto(
        model, subj_id, info,
        max_semillas=max_semillas,
        step_size=step_size,
        max_steps=max_steps,
        device=device,
        out_dir=out_dir,
    )

    if not streamlines_pred:
        print(f"[{subj_id}] Sin streamlines predichas; se omite DFD.")
        return np.nan

    # Cargar tractografía GT a partir de los .trk
    print(f"[{subj_id}] [2] Cargando tractografía ground truth")
    trk_list = info.get("trk_list", [])
    streamlines_gt = []

    for trk_path in trk_list:
        obj = load_trk(trk_path)
        for sl in obj.streamlines:
            streamlines_gt.append(np.asarray(sl, dtype=np.float32))

    if not streamlines_gt:
        print(f"[{subj_id}] Sin tractografía GT; se omite DFD.")
        return np.nan

    # [3] Métrica DFD (pred a GT y viceversa)
    print(f"[{subj_id}] [3] Calculando DFD simétrico")
    dfd_p2g, dfd_g2p, dfd_sym = mean_direct_flip_distance(
        streamlines_pred,
        streamlines_gt,
        n_points=20,       # puntos de muestreo por streamline
        max_pairs=1000,    # pares a evaluar distancia
    )

    print(f"[{subj_id}]    DFD pred->GT : {dfd_p2g:.3f} mm")
    print(f"[{subj_id}]    DFD GT->pred : {dfd_g2p:.3f} mm")
    print(f"[{subj_id}]    DFD simétrica: {dfd_sym:.3f} mm")

    return dfd_sym



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

for subj_id, info in test_subjects_data.items():
        print("\n=== Test sujeto:", subj_id, "===")
        d = evaluar_sujeto_test(
            model, subj_id, info,
            max_semillas=100000,     
            step_size=1.0,
            max_steps=200,
            device=None,
            out_dir=path_final,
        )