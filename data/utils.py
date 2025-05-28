import numpy as np

def IFFTNc(x, axes=(0,1)):
    for ax in axes:
        x = np.sqrt(x.shape[ax]) * np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(x, axes=ax), axis=ax), axes=ax)
    return x


def crop_center(img, cropx, cropy):
    if len(img.shape) == 2:
        x, y = img.shape
        startx = x // 2 - (cropx // 2)
        starty = y // 2 - (cropy // 2)
        return img[startx:startx + cropx, starty:starty + cropy]
    elif len(img.shape) == 4:
        _, _, x, y = img.shape
        startx = x // 2 - (cropx // 2)
        starty = y // 2 - (cropy // 2)
        return img[..., startx:startx + cropx, starty:starty + cropy]
    elif len(img.shape) == 3:
        _, x, y = img.shape
        startx = x // 2 - (cropx // 2)
        starty = y // 2 - (cropy // 2)
        return img[:, startx:startx + cropx, starty:starty + cropy]

# centered zero-padding
def zpad(x, s, mode='constant'):
    # x: input data
    # s: desired size
    # mode: padding mode (constant, ...)
    if type(s) is not np.ndarray:
        s = np.asarray(s, dtype='f')

    if type(x) is not np.ndarray:
        x = np.asarray(x, dtype='f')

    m = np.asarray(np.shape(x), dtype='f')
    if len(m) < len(s):
        m = [m, np.ones(1, len(s) - len(m))]

    if np.sum(m == s) == len(m):
        return x

    idx = list()
    diff = list()
    for n in range(np.size(s)):

        if np.remainder(s[n], 2) == 0:
            idx.append(np.arange(np.floor(s[n] / 2) + 1 + np.ceil(-m[n] / 2) - 1, np.floor(s[n] / 2) + np.ceil(m[n] / 2)))
        else:
            idx.append(np.arange(np.floor(s[n] / 2) + np.ceil(-m[n] / 2) - 1, np.floor(s[n] / 2) + np.ceil(m[n] / 2) - 1))

        if s[n] != m[n]:
            diff.append( ( int(np.abs(idx[n][0])), int(np.abs(s[n]-1 - idx[n][-1])) ) )
        else:
            diff.append( (0, 0) )

    padval = tuple(i for i in diff)
    x = np.pad(x, padval, mode=mode)
    return x


# centered cropping
def crop(x, s):
    # x: input data
    # s: desired size
    if type(s) is not np.ndarray:
        s = np.asarray(s, dtype='f')

    if type(x) is not np.ndarray:
        x = np.asarray(x, dtype='f')

    m = np.asarray(np.shape(x), dtype='f')

    if m[0] < s[0]:
        x = zpad(x , [s[0], m[1], m[2]])  # change with zpad m[2]
        m[0] = s[0]
    if m[1] < s[1]:
        x = zpad(x , [m[0], s[1], m[2]])  # change with zpad m[2]
        m[1] = s[1]
    

    if len(m) < len(s):
        m = [m, np.ones(1, len(s) - len(m))]

    if np.sum(m == s) == len(m):
        return x

    idx = list()
    for n in range(np.size(s)):
        if np.remainder(s[n], 2) == 0:
            idx.append(list(np.arange(np.floor(m[n] / 2) + 1 + np.ceil(-s[n] / 2) - 1, np.floor(m[n] / 2) + np.ceil(s[n] / 2), dtype=int)))
        else:
            idx.append(list(np.arange(np.floor(m[n] / 2) + np.ceil(-s[n] / 2) - 1, np.floor(m[n] / 2) + np.ceil(s[n] / 2) - 1), dtype=int))

    index_arrays = np.ix_(*idx)
    return x[index_arrays]


def img_preprocessing(img, num_group_frames, img_size, normalize):
        # img: (num_group_frames, MM, NN) , 3 , 224 x 224 , true
        # takes only one slice at a time, all group frames (f0,f1,f2) are taken at once slice by slice
        # print("Image shape [0] in img_preprocessing when taking one slice", img.shape)
        if img.ndim == 3 and img.shape[0] == num_group_frames and num_group_frames != 1:
            if img.shape[-1] < img_size[-1] or img.shape[-2] < img_size[-2]:
                img = zpad(img, (img.shape[0], *img_size))
            img = crop_center(img, img_size[0], img_size[1])
        elif img.ndim == 4:
            if img.shape[-1] < img_size[-1] or img.shape[-2] < img_size[-2]:
                img = zpad(img, (*img.shape[0:2], *img_size))
            img = crop_center(img, img_size[0], img_size[1])
        if normalize:
            epsilon = 1e-8
            img = (img - np.min(img)) / (np.max(img) - np.min(img) + epsilon)
        return img


def img_preprocessing_batch(img, num_group_frames, img_size, normalize):
    # img: (n_slices, n_frames, MM, NN) , 3 , 224 x 224 , true
    n_slices = img.shape[0]
    return np.stack([img_preprocessing(img[z], num_group_frames, img_size, normalize) for z in range(n_slices)])


def get_neighboring_frames(n_frames, n_t):
    id1, id2 = [], []
    for t in n_t:
        idx1, idx2 = t - 1, t + 1
        if t == 0:
            idx1 = n_frames - 1
        if t == (n_frames - 1):
            idx2 = 0
        id1.append(idx1)
        id2.append(idx2)
    return id1, id2