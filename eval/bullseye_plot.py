""" This module contains functions to plot a bullseye plot for the given subject data.
It is a core component for AHA plot used in the DeepStrain model."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .utils_strain import polar2cart


def plot_bullseye(sub_name, data, mu, vmin=None, vmax=None, savepath=None, cmap='RdBu_r', label='GPRS (%)',
                  std=None, cbar=True, color='white', fs=20, xshift=0, yshift=0, ptype='mesh', frac=False):
    """Plot a bullseye plot for the given subject data. This method is from DeepStrain model"""
    
    try:
        
        if data is not None and mu is not None:
        
            data = np.concatenate((data, data[:1]), 0)  # fill x map

            rho = np.arange(0, 4, 4.0 / data.shape[1])
            Theta = np.deg2rad(range(data.shape[0]))
            [_, r] = np.meshgrid(Theta, rho)

            fig, ax = plt.subplots(figsize=(15, 15))
            # fig.subplots_adjust(left=0,right=1,bottom=0,top=1)
            # ax.axis('tight') #creates errors
            # ax.axis('off')
            if ptype == 'mesh':
                im = ax.pcolormesh(r * np.cos(Theta), r * np.sin(Theta), 100 * data.T,
                                vmin=vmin, vmax=vmax, cmap=cmap, shading='gouraud')
            else:
                im = ax.contourf(r * np.cos(Theta), r * np.sin(Theta), 100 * data.T,
                                vmin=vmin, vmax=vmax, cmap=cmap, shading='gouraud')
            if cbar:
                # cbar = plt.colorbar(im, cax=fig.add_axes([0.15, -0.03, 0.7, 0.05]), orientation='horizontal')
                # cbar = plt.colorbar(im, cax=fig.add_axes([0.1, 0.04, 0.7, 0.03]), orientation='horizontal')
                cbar = plt.colorbar(im, cax=fig.add_axes([0.15, 0.06, 0.7, 0.03]), orientation='horizontal')

                new_ticks = []
                new_ticks_labels = []
                for i, tick in enumerate(cbar.ax.get_xticks()):
                    if i % 2 == 0:
                        new_ticks.append(np.round(tick))
                        new_ticks_labels.append(str(int(np.round(tick))))

                cbar.set_ticks(new_ticks);
                cbar.set_ticklabels(new_ticks_labels);

                # override if vmin is provided, assume vmax is provided too for now
                if vmin is not None:
                    cbar.set_ticks([vmin, (vmax + vmin) / 2.0, vmax]);
                    cbar.set_ticklabels(['%d' % (i) for i in [vmin, (vmax + vmin) / 2.0, vmax]]);
                cbar.ax.tick_params(labelsize=18)
                cbar.set_label(label, fontsize=22, weight='bold')

            ax.axis('off')
            if std is not None:
                draw_circle_group(ax, 100 * np.array(mu), 100 * np.array(std))
            if frac:
                draw_circle_frac(ax, np.array(mu), color=color)
            else:
                draw_circle(ax, 100 * np.array(mu), color=color, fs=32, xshift=xshift, yshift=yshift)
            if savepath is not None:
                if not cbar:
                    plt.tight_layout()
                plt.savefig(savepath, dpi=600)
            # plt.show()
        else:
            print(f"Data or mu is None for subject: {sub_name}. Skipping this subject...")
            return
    except Exception as e:
        print(f"Error in plotting bullseye for subject: {sub_name}, error: {e}")
        print("Skipping this subject...")
        pass


def draw_circle_frac(ax, mu, width=8, fs=28, color='white'):
    circle1 = plt.Circle((0, 0), 1, color='black', fill=False, linewidth=width)
    circle2 = plt.Circle((0, 0), 2, color='black', fill=False, linewidth=width)
    circle3 = plt.Circle((0, 0), 3, color='black', fill=False, linewidth=width)
    circle4 = plt.Circle((0, 0), 4, color='black', fill=False, linewidth=width)

    ax.add_artist(circle1)
    ax.add_artist(circle2)
    ax.add_artist(circle3)
    ax.add_artist(circle4)

    j = 0
    for i in range(6):
        theta_i = i * 60 * np.pi / 180 + 60 * np.pi / 180
        xi, yi = polar2cart(2, theta_i)
        xf, yf = polar2cart(4, theta_i)

        l = Line2D([xi, xf], [yi, yf], color='black', linewidth=width)
        ax.add_line(l)

        xi, yi = polar2cart(3.5, theta_i + 2 * np.pi / 12)
        ax.text(xi - .3, yi, '%.2f' % (mu[j]), weight='bold', fontsize=fs, color=color);
        xi, yi = polar2cart(2.5, theta_i + 2 * np.pi / 12)
        ax.text(xi - .3, yi, '%.2f' % (mu[j + 6]), weight='bold', fontsize=fs, color=color);
        j += 1

    j += 6
    LABELS = ['ANT', 'SEPT', 'INF', 'LAT']
    for i in range(4):
        theta_i = i * 90 * np.pi / 180 - 45
        xi, yi = polar2cart(1, theta_i)
        xf, yf = polar2cart(2, theta_i)
        l = Line2D([xi, xf], [yi, yf], color='black', linewidth=width)
        ax.add_line(l)

        xi, yi = polar2cart(1.5, theta_i + 2 * np.pi / 8)

        ax.text(xi - .3, yi, '%.2f' % (mu[j]), weight='bold', fontsize=fs, color=color);
        j += 1;
        xi, yi = polar2cart(5, theta_i + 2 * np.pi / 8)

    ax.text(0 - .3, 0 - .3, '%.2f' % (mu[j]), weight='bold', fontsize=fs, color=color)


def draw_circle(ax, mu, width=4, fs=15, xshift=0, yshift=0, color='white'):
    shift = 0.055

    circle1 = plt.Circle((0, 0), 1 - shift, color='black', fill=False, linewidth=width)
    circle2 = plt.Circle((0, 0), 2 - shift, color='black', fill=False, linewidth=width)
    circle3 = plt.Circle((0, 0), 3 - shift, color='black', fill=False, linewidth=width)
    circle4 = plt.Circle((0, 0), 4 - shift, color='black', fill=False, linewidth=width)

    ax.add_artist(circle1)
    ax.add_artist(circle2)
    ax.add_artist(circle3)
    ax.add_artist(circle4)

    j = 0
    for i in range(6):
        theta_i = i * 60 * np.pi / 180 + 60 * np.pi / 180
        xi, yi = polar2cart(2 - shift, theta_i)
        xf, yf = polar2cart(4 - shift, theta_i)

        l = Line2D([xi, xf], [yi, yf], color='black', linewidth=width)
        ax.add_line(l)

        xi, yi = polar2cart(3.5 - shift, theta_i + 2 * np.pi / 12)
        ax.text(xi - .4 - xshift, yi - yshift, '%d' % (mu[j]), weight='bold', fontsize=fs, color=color);
        xi, yi = polar2cart(2.5 - shift, theta_i + 2 * np.pi / 12)
        ax.text(xi - .4 - xshift, yi - yshift, '%d' % (mu[j + 6]), weight='bold', fontsize=fs, color=color);
        j += 1

    j += 6
    # LABELS = ['ANT', 'SEPT', 'INF', 'LAT']
    for i in range(4):
        theta_i = i * 90 * np.pi / 180 + 45 * np.pi / 180
        xi, yi = polar2cart(1 - shift, theta_i)
        xf, yf = polar2cart(2 - shift, theta_i)
        l = Line2D([xi, xf], [yi, yf], color='black', linewidth=width)
        ax.add_line(l)

        xi, yi = polar2cart(1.5 - shift, theta_i + 2 * np.pi / 8)

        ax.text(xi - .4 - xshift, yi - yshift, '%d' % (mu[j]), weight='bold', fontsize=fs, color=color);
        j += 1;
        # xi, yi = polar2cart(5, theta_i + 2 * np.pi / 8)

    ax.text(-.4 - xshift, 0 - yshift, '%d' % (mu[j]), weight='bold', fontsize=fs, color=color)


def draw_circle_group(ax, mu, std, width=4, fs=14, color='white'):
    circle1 = plt.Circle((0, 0), 1, color='black', fill=False, linewidth=width)
    circle2 = plt.Circle((0, 0), 2, color='black', fill=False, linewidth=width)
    circle3 = plt.Circle((0, 0), 3, color='black', fill=False, linewidth=width)
    circle4 = plt.Circle((0, 0), 3.95, color='black', fill=False, linewidth=width)

    ax.add_artist(circle1)
    ax.add_artist(circle2)
    ax.add_artist(circle3)
    ax.add_artist(circle4)

    j = 0
    for i in range(6):
        theta_i = i * 60 * np.pi / 180 + 60 * np.pi / 180
        xi, yi = polar2cart(2, theta_i)
        xf, yf = polar2cart(4, theta_i)

        l = Line2D([xi, xf], [yi, yf], color='black', linewidth=width)
        ax.add_line(l)

        xi, yi = polar2cart(3.5, theta_i + 2 * np.pi / 12)
        ax.text(xi - .6, yi, '%d(%d)' % (mu[j], std[j]), weight='bold', fontsize=fs, color=color);
        xi, yi = polar2cart(2.5, theta_i + 2 * np.pi / 12)
        ax.text(xi - .6, yi, '%d(%d)' % (mu[j + 6], std[j + 6]), weight='bold', fontsize=fs, color=color);
        j += 1

    j += 6
    LABELS = ['ANT', 'SEPT', 'INF', 'LAT']
    for i in range(4):
        theta_i = i * 90 * np.pi / 180
        xi, yi = polar2cart(1, theta_i)
        xf, yf = polar2cart(2, theta_i)
        l = Line2D([xi, xf], [yi, yf], color='black', linewidth=width)
        ax.add_line(l)

        xi, yi = polar2cart(1.5, theta_i + 2 * np.pi / 8)

        ax.text(xi - .6, yi - 0.1, '%d(%d)' % (mu[j], std[j]), weight='bold', fontsize=fs, color=color);
        j += 1;
        xi, yi = polar2cart(5, theta_i + 2 * np.pi / 8)

    ax.text(0 - .3, 0 - .2, '%d(%d)' % (mu[j], std[j]), weight='bold', fontsize=fs, color=color)