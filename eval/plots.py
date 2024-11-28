from scipy.interpolate import make_interp_spline
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.ndimage.measurements import center_of_mass
from .utils_strain import roll_to_center

def plot_Err_Ecc(data_list):
    x = np.arange(len(data_list[0])) / (len(data_list[0]) - 1)
    fig, ax = plt.subplots(1, figsize=(5, 4))
    x_new = np.linspace(x.min(), x.max(), 100)  # 300 points for a smoother curve
    # Create a cubic spline interpolation of the data
    colors = ['red', 'blue', 'violet', 'green', 'yellow', 'orange']
    labels = ['Radial', 'Circumferential']
    for i, data in enumerate(data_list):
        spline = make_interp_spline(x, data, k=3)
        y_smooth = spline(x_new)
        max_idx_data = np.argmax(np.abs(data))
        max_x_data = x[max_idx_data]
        max_val_data = data[max_idx_data]
        ax.plot(x_new, y_smooth, color=colors[i], label=labels[i])
        # Mark the max of data1 and min of data2 on the plot
        ax.scatter(max_x_data, max_val_data, color=colors[i], marker='o', zorder=5, label='')
    # ax.set_ylim(-0.09,0.24)
    ax.set_xlim(-0.0, 1.0)
    sns.set(font_scale=1.2)
    ax.legend()


def plot_E_on_img(img, mask_es, ES, Myo_label, E, map):
    slice_z = 6
    img_es = np.transpose(img[:, ES], (1, 2, 0))
    cx, cy, cz = center_of_mass(mask_es == 1)
    img_es = roll_to_center(img_es, cx, cy)
    mask_roll = roll_to_center(mask_es, cx, cy)
    mask_E = E[:, :, :, ES].mean(2)
    mask_E[mask_roll[..., ES] != Myo_label] = 0
    plt.imshow(img_es[..., slice_z], cmap='gray')
    plt.imshow(np.ma.masked_where(mask_roll[..., ES] != Myo_label, mask_E), cmap=map)
    plt.axis('off')
    plt.colorbar()
    plt.show()