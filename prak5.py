import numpy as np
from PIL import Image
from scipy.fftpack import dctn, idctn
from skimage.metrics import structural_similarity as ssim
from experiments import brightness, jpeg_compress
import matplotlib.pyplot as plt
T = 80
K = 12
Z = 2

def arnold(bits, iterations):
    n = bits.shape[0]
    res = bits.copy()
    for _ in range(iterations):
        new = np.zeros_like(res)
        for i in range(n):
            for j in range(n):
                new[(i + j) % n, (i + 2 * j) % n] = res [i,j]
        res = new
    return res

def iarnold(bits, iterations):
    n = bits.shape[0]
    res = bits.copy()
    for _ in range(iterations):
        new = np.zeros_like(res)
        for i in range(n):
            for j in range(n):
                new[(2*i - j) % n, (-i + j) % n] = res [i,j]
        res = new
    return res

def wm_to_bits(path):
    red = np.array(Image.open(path))[:,:,0]
    height, width = red.shape
    bits = np.zeros_like(red)

    for i in range(height):
        for j in range(width):
            if red[i,j] == 0:
                bits[i][j] = 1
            else:
                bits[i][j] = 0
    return(bits)

def get_cb(path):
    img = Image.open(path).convert("YCbCr")
    ycbcr = np.array(img).astype(np.float32)
    cb = ycbcr[:, :, 1].copy()
    return(cb)

def apply_dct(cb):
    cb = cb.astype(np.float32) - 128
    height, width = cb.shape
    dct_matrix = np.zeros_like(cb, dtype=np.float32)

    for i in range(0, height, 8):
        for j in range(0, width, 8):
            block = cb[i:i+8, j:j+8].copy()
            dct_block = dctn(block, norm='ortho')
            dct_matrix[i:i+8, j:j+8] = dct_block.copy()
    return dct_matrix

def apply_idct(dct_matrix):
    height, width = dct_matrix.shape
    cb = np.zeros_like(dct_matrix, dtype=np.float32)

    for i in range(0, height, 8):
        for j in range(0, width, 8):
            block = dct_matrix[i:i+8, j:j+8].copy()
            idct_block = idctn(block, norm='ortho')
            cb[i:i+8, j:j+8] = idct_block.copy()
    cb+=128
    return(cb) 

def mod_power(b, f1, f2):
    arr9 = [b[0][0], b[0][1], b[1][0], b[1][1], b[0][2], b[0][3], b[1][2], b[2][1], b[2][0]]
    arr9.sort()
    med = arr9[4]
    if abs(b[f1][f2])>1000 or abs(b[f1][f2])<1:
        return(abs(Z*med))
    else:
        return(abs(Z*(b[f1][f2]-med)/b[f1][f2]))

def embed_wm(path_out, path_image = "cat.png", path_wm = "wm.png", frequency = (3, 3)):
    bits = arnold(wm_to_bits(path_wm), iterations=1)
    dct_matrix = apply_dct(get_cb(path_image))
    height, width = bits.shape
    new_dct_matrix = dct_matrix.copy()
    f1 = frequency[0]-1
    f2 = frequency[1]-1
 
    for i in range(height):
        for j in range(width):
            block1 = new_dct_matrix[8*i:8*i+8, 8*j:8*j+8].copy()
            block2 = new_dct_matrix[8*i:8*i+8, 8*j+8:8*j+16].copy()
            
            M = mod_power(block2.copy(), f1, f2)
            
            D = block2[f1][f2] - block1[f1][f2]
            if M<0.01: M=0.01
            
            if bits[i][j] == 1:
                if D > T - K:
                    while D > T - K:
                        block2[f1][f2] -= M
                        D = block2[f1][f2] - block1[f1][f2]
                elif K > D > -T/2:
                    while K > D:
                        block2[f1][f2] += M
                        D = block2[f1][f2] - block1[f1][f2]
                elif D < -T/2:
                    while D > -T-K:
                        block2[f1][f2] -= M
                        D = block2[f1][f2] - block1[f1][f2]
            elif bits[i][j]==0:
                if D > T/2:
                    while D <= T + K:
                        block2[f1][f2] += M
                        D = block2[f1][f2] - block1[f1][f2]
                elif -K < D < T/2:
                    while D >= -K:
                        block2[f1][f2] -= M
                        D = block2[f1][f2] - block1[f1][f2]
                elif D < K - T:
                    while D <= K - T:
                        block2[f1][f2] += M
                        D = block2[f1][f2] - block1[f1][f2]
            
            new_dct_matrix[8*i:8*i+8, 8*j+8:8*j+16] = block2.copy()
    
    cb = apply_idct(new_dct_matrix)
    img = Image.open(path_image).convert("YCbCr")
    ycbcr = np.array(img)
    ycbcr[:, :, 1] = np.round(cb).astype(np.uint8).copy()
    img_ycbcr = Image.fromarray(ycbcr, mode='YCbCr')
    img_ycbcr.convert("RGB").save(path_out)

def bits_to_image(bits, path):
    arr = (1 - bits) * 255 
    img_array = np.stack([arr.astype(np.uint8)]*3, axis=-1)
    img = Image.fromarray(img_array, mode='RGB')
    img.save(path)

def extract_wm(path_image,path_out, frequency = (3, 3)):
    dct_matrix = apply_dct(get_cb(path_image))
    height, width =dct_matrix.shape
    height = height//8-1
    width = width//8-1
    f1 = frequency[0]-1
    f2 = frequency[1]-1
    bits = np.zeros((height, width), dtype=np.uint8)

    for i in range(height):
        for j in range(width):
            block1 = dct_matrix[8*i:8*i+8, 8*j:8*j+8].copy()
            block2 = dct_matrix[8*i:8*i+8, 8*j+8:8*j+16].copy()
            D = block2[f1][f2] - block1[f1][f2]
            
            if (D < -T) or (0 < D < T):
                bits[i][j] = 1
            else: bits[i][j] = 0

    bits_to_image(iarnold(bits, iterations=1), path_out)

def ber(path_old, path_new):
    message1 = wm_to_bits(path_old).flatten()
    message2 = wm_to_bits(path_new).flatten()
    length = len(message1)
    err = 0
    for i in range(length):
        if message1[i]!=message2[i]: err+=1
    return err/length



arr_ssim = []
arr_ber = []
# embed_wm('output.png')
# extract_wm('output.png', 'extracted_wm.png')

'''
arr_T = [20, 50, 80, 110, 140, 170, 200]
for i in arr_T:
    T = i
    path_img = 'cat T='+str(T)+'.png'
    path_wm = 'wm T='+str(T)+'.png'
    embed_wm(path_img)
    extract_wm(path_img, path_wm)
    arr_ssim.append(ssim(np.array(Image.open('cat.png')),np.array(Image.open(path_img)), data_range=255, channel_axis=-1))
    arr_ber.append(ber('wm.png', path_wm))

plt.figure(figsize=(6, 4))
plt.plot(arr_T, arr_ssim, 'o-')
plt.xlabel("T")
plt.ylabel("SSIM")
plt.title("T-SSIM")
plt.grid(True)
plt.savefig("T-SSIM.png")
plt.show()

plt.figure(figsize=(6, 4))
plt.plot(arr_T, arr_ber, 's-', color='red')
plt.xlabel("T")
plt.ylabel("BER")
plt.title("T-BER")
plt.grid(True)
plt.savefig("T-BER.png")
plt.show()
'''

'''
arr_K = [4, 8, 12, 16, 20, 24, 28, 32, 36, 40]
for i in arr_K:
    K = i
    path_img = 'cat K='+str(K)+'.png'
    path_wm = 'wm K='+str(K)+'.png'
    embed_wm(path_img)
    extract_wm(path_img, path_wm)
    arr_ssim.append(ssim(np.array(Image.open('cat.png')),np.array(Image.open(path_img)), data_range=255, channel_axis=-1))
    arr_ber.append(ber('wm.png', path_wm))
    
plt.figure(figsize=(6, 4))
plt.plot(arr_K, arr_ssim, 'o-')
plt.xlabel("K")
plt.ylabel("SSIM")
plt.title("K-SSIM")
plt.grid(True)
plt.savefig("K-SSIM.png")
plt.show()

plt.figure(figsize=(6, 4))
plt.plot(arr_K, arr_ber, 's-', color='red')
plt.xlabel("K")
plt.ylabel("BER")
plt.title("K-BER")
plt.grid(True)
plt.savefig("K-BER.png")
plt.show()
'''

'''
arr_Z = [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5]
for i in arr_Z:
    Z = i
    path_img = 'cat Z='+str(Z)+'.png'
    path_wm = 'wm Z='+str(Z)+'.png'
    embed_wm(path_img)
    extract_wm(path_img, path_wm)
    arr_ssim.append(ssim(np.array(Image.open('cat.png')),np.array(Image.open(path_img)), data_range=255, channel_axis=-1))
    arr_ber.append(ber('wm.png', path_wm))

plt.figure(figsize=(6, 4))
plt.plot(arr_Z, arr_ssim, 'o-')
plt.xlabel("Z")
plt.ylabel("SSIM")
plt.title("Z-SSIM")
plt.grid(True)
plt.savefig("Z-SSIM.png")
plt.show()

plt.figure(figsize=(6, 4))
plt.plot(arr_Z, arr_ber, 's-', color='red')
plt.xlabel("Z")
plt.ylabel("BER")
plt.title("Z-BER")
plt.grid(True)
plt.savefig("Z-BER.png")
plt.show()
'''
'''
for l in [12, 25, 50, 300, 800]:
    K = l
    embed_wm('output.png')
    arr_jpeg = [80, 85, 90, 95, 99]
    arr_ber = []
    for i in arr_jpeg:
        path_img = 'cat jpeg='+str(i)+'.jpeg'
        path_wm = 'wm jpeg='+str(i)+'.png'
        jpeg_compress('output.png',path_img, i)
        extract_wm(path_img, path_wm)
        arr_ber.append(ber('wm.png', path_wm))

    plt.figure(figsize=(6, 4))
    plt.plot(arr_jpeg, arr_ber, 'o-', linewidth=2, markersize=6, color='red')
    plt.xlabel("JPEG")
    plt.ylabel("BER")
    plt.title("JPEG-BER")
    plt.grid(True, alpha=0.3)
    plt.gca().invert_xaxis()
    plt.savefig(f"JPEG-K={l}.png", dpi=150)
    plt.show()
'''

'''
for l in [80, 160, 800]:
    T = l
    embed_wm('output.png')
    arr_jpeg = [80, 85, 90, 95, 99]
    arr_ber = []
    for i in arr_jpeg:
        path_img = 'cat jpeg='+str(i)+'.jpeg'
        path_wm = 'wm jpeg='+str(i)+'.png'
        jpeg_compress('output.png',path_img, i)
        extract_wm(path_img, path_wm)
        arr_ber.append(ber('wm.png', path_wm))

    plt.figure(figsize=(6, 4))
    plt.plot(arr_jpeg, arr_ber, 'o-', linewidth=2, markersize=6, color='red')
    plt.xlabel("JPEG")
    plt.ylabel("BER")
    plt.title("JPEG-BER")
    plt.grid(True, alpha=0.3)
    plt.gca().invert_xaxis()
    plt.savefig(f"JPEG-T={l}.png", dpi=150)
    plt.show()
'''

'''
for l in [12, 50]:
    K = l
    embed_wm('output.png')
    arr_br = [0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3]
    arr_ber = []
    for i in arr_br:
        path_img = 'cat bright='+str(i)+'.jpeg'
        path_wm = 'wm bright='+str(i)+'.png'
        brightness('output.png',path_img, i)
        extract_wm(path_img, path_wm)
        arr_ber.append(ber('wm.png', path_wm))
        
    plt.figure(figsize=(6, 4))
    plt.bar(arr_br, arr_ber, color='skyblue', edgecolor='black',  width = 0.01)
    plt.xlabel("Brightness")
    plt.ylabel("Bright-BER")
    plt.ylim(0, 0.5)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(f"Bright-K={l}.png")
    plt.show()
'''

'''
for l in [160, 800]:
    T = l
    embed_wm('output.png')
    arr_br = [0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3]
    arr_ber = []
    for i in arr_br:
        path_img = 'cat bright='+str(i)+'.jpeg'
        path_wm = 'wm bright='+str(i)+'.png'
        brightness('output.png',path_img, i)
        extract_wm(path_img, path_wm)
        arr_ber.append(ber('wm.png', path_wm))
        
    plt.figure(figsize=(6, 4))
    plt.bar(arr_br, arr_ber, color='skyblue', edgecolor='black',  width = 0.01)
    plt.xlabel("Brightness")
    plt.ylabel("Bright-BER")
    plt.ylim(0, 0.5)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(f"Bright-T={l}.png")
    plt.show()
'''
