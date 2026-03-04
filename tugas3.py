import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from math import log10, sqrt

# ============================================================
# 1. LOAD DUA CITRA (OBJEK SAMA, PERSPEKTIF BERBEDA)
# ============================================================

img_ref = cv2.imread("landscape.png")   # Referensi (lurus)
img_test = cv2.imread("potrait.png")  # Miring / perspektif berbeda

img_ref = cv2.cvtColor(img_ref, cv2.COLOR_BGR2RGB)
img_test = cv2.cvtColor(img_test, cv2.COLOR_BGR2RGB)

rows, cols, _ = img_ref.shape


# ============================================================
# 2. TRANSFORMASI GEOMETRIK DASAR (BERBASIS MATRIKS)
# ============================================================

# ---------------- TRANSLASI ----------------
tx, ty = 80, 40
T = np.float32([
    [1, 0, tx],
    [0, 1, ty]
])
translated = cv2.warpAffine(img_ref, T, (cols, rows))


# ---------------- ROTASI ----------------
angle = 30
center = (cols//2, rows//2)
R = cv2.getRotationMatrix2D(center, angle, 1.0)
rotated = cv2.warpAffine(img_ref, R, (cols, rows))


# ---------------- SCALING ----------------
sx, sy = 0.7, 0.7
S = np.float32([
    [sx, 0, 0],
    [0, sy, 0]
])
scaled = cv2.warpAffine(img_ref, S, (cols, rows))


# ============================================================
# 3. TRANSFORMASI AFFINE (3 TITIK)
# ============================================================

pts1_aff = np.float32([[50,50], [200,50], [50,200]])
pts2_aff = np.float32([[10,100], [200,50], [100,250]])

start_aff = time.time()
M_aff = cv2.getAffineTransform(pts1_aff, pts2_aff)
affine_result = cv2.warpAffine(img_test, M_aff, (cols, rows))
time_affine = time.time() - start_aff


# ============================================================
# 4. TRANSFORMASI PERSPEKTIF (4 TITIK)
# ============================================================

# Sesuaikan titik dengan gambar kamu
pts_src = np.float32([
    [100,80],
    [500,60],
    [80,700],
    [520,720]
])

pts_dst = np.float32([
    [0,0],
    [cols-1,0],
    [0,rows-1],
    [cols-1,rows-1]
])

start_p = time.time()
M_persp = cv2.getPerspectiveTransform(pts_src, pts_dst)
perspective_nearest = cv2.warpPerspective(
    img_test, M_persp, (cols, rows),
    flags=cv2.INTER_NEAREST)
time_nearest = time.time() - start_p

start_p = time.time()
perspective_bilinear = cv2.warpPerspective(
    img_test, M_persp, (cols, rows),
    flags=cv2.INTER_LINEAR)
time_bilinear = time.time() - start_p

start_p = time.time()
perspective_bicubic = cv2.warpPerspective(
    img_test, M_persp, (cols, rows),
    flags=cv2.INTER_CUBIC)
time_bicubic = time.time() - start_p


# ============================================================
# 5. METRIK EVALUASI
# ============================================================

def mse(imgA, imgB):
    return np.mean((imgA.astype("float") - imgB.astype("float")) ** 2)

def psnr(imgA, imgB):
    mse_val = mse(imgA, imgB)
    if mse_val == 0:
        return 100
    return 20 * log10(255.0 / np.sqrt(mse_val))


print("========== EVALUASI AFFINE ==========")
print("MSE  :", mse(img_ref, affine_result))
print("PSNR :", psnr(img_ref, affine_result))
print("Time :", time_affine)

print("\n========== EVALUASI PERSPEKTIF ==========")

print("\nNearest")
print("MSE  :", mse(img_ref, perspective_nearest))
print("PSNR :", psnr(img_ref, perspective_nearest))
print("Time :", time_nearest)

print("\nBilinear")
print("MSE  :", mse(img_ref, perspective_bilinear))
print("PSNR :", psnr(img_ref, perspective_bilinear))
print("Time :", time_bilinear)

print("\nBicubic")
print("MSE  :", mse(img_ref, perspective_bicubic))
print("PSNR :", psnr(img_ref, perspective_bicubic))
print("Time :", time_bicubic)


# ============================================================
# 6. VISUALISASI
# ============================================================

plt.figure(figsize=(15,10))

plt.subplot(2,3,1)
plt.imshow(img_ref)
plt.title("Reference")
plt.axis("off")

plt.subplot(2,3,2)
plt.imshow(img_test)
plt.title("Test (Portrait)")
plt.axis("off")

plt.subplot(2,3,3)
plt.imshow(affine_result)
plt.title("Affine")
plt.axis("off")

plt.subplot(2,3,4)
plt.imshow(perspective_nearest)
plt.title("Perspective - Nearest")
plt.axis("off")

plt.subplot(2,3,5)
plt.imshow(perspective_bilinear)
plt.title("Perspective - Bilinear")
plt.axis("off")

plt.subplot(2,3,6)
plt.imshow(perspective_bicubic)
plt.title("Perspective - Bicubic")
plt.axis("off")

plt.tight_layout()
plt.show()