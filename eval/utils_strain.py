import numpy as np
from scipy.interpolate import interp2d
from matplotlib.lines import Line2D
from scipy.ndimage.measurements import center_of_mass


class Tensor():

    def __init__(self, Exx, Exy, Exz, Eyx, Eyy, Eyz, Ezx, Ezy, Ezz):
        self.E1, self.E2, self.E3 = Exx.copy(), Exy.copy(), Exz.copy()
        self.E4, self.E5, self.E6 = Eyx.copy(), Eyy.copy(), Eyz.copy()
        self.E7, self.E8, self.E9 = Ezx.copy(), Ezy.copy(), Ezz.copy()

    def asmat(self):
        return np.array([[self.E1, self.E2, self.E3],
                         [self.E4, self.E5, self.E6],
                         [self.E7, self.E8, self.E9]]).transpose((2, 3, 4, 0, 1))

    def asvoigt(self):
        return self.E1, self.E2, self.E3, self.E4, self.E5, self.E6, self.E7, self.E8, self.E9

    def transpose(self):
        return Tensor(self.E1, self.E4, self.E7, self.E2, self.E5, self.E8, self.E3, self.E6, self.E9)

    def identity_add(self):
        self.E1 += 1;
        self.E5 += 1;
        self.E9 += 1

    def identity_subtract(self):
        self.E1 -= 1;
        self.E5 -= 1;
        self.E9 -= 1

    @staticmethod
    def dot(X, Y):
        X1, X2, X3, X4, X5, X6, X7, X8, X9 = X.asvoigt()
        Y1, Y2, Y3, Y4, Y5, Y6, Y7, Y8, Y9 = Y.asvoigt()

        Z1, Z2, Z3 = X1 * Y1 + X2 * Y4 + X3 * Y7, X1 * Y2 + X2 * Y5 + X3 * Y8, X1 * Y3 + X2 * Y6 + X3 * Y9
        Z4, Z5, Z6 = X4 * Y1 + X5 * Y4 + X6 * Y7, X4 * Y2 + X5 * Y5 + X6 * Y8, X4 * Y3 + X5 * Y6 + X6 * Y9
        Z7, Z8, Z9 = X7 * Y1 + X8 * Y4 + X9 * Y7, X7 * Y2 + X8 * Y5 + X9 * Y8, X7 * Y3 + X8 * Y6 + X9 * Y9

        return Tensor(Z1, Z2, Z3, Z4, Z5, Z6, Z7, Z8, Z9)

def _roll(x, rx, ry):
    x = np.roll(x, rx, axis=0)
    return np.roll(x, ry, axis=1)


def _roll_to_center(x, cx, cy):
    nx, ny = x.shape[:2]
    return _roll(x, int(nx // 2 - cx), int(ny // 2 - cy))


def _py_ang(v1, v2):
    """ Returns the angle in degrees between vectors 'v1' and 'v2'. """
    cosang = np.dot(v1, v2)
    sinang = np.linalg.norm(np.cross(v1, v2))
    return np.rad2deg(np.arctan2(sinang, cosang))


def _polar_grid(nx=128, ny=128):
    x, y = np.meshgrid(np.linspace(-nx // 2, nx // 2, nx), np.linspace(-ny // 2, ny // 2, ny))
    phi = (np.rad2deg(np.arctan2(y, x)) + 180).T
    r = np.sqrt(x ** 2 + y ** 2 + 1e-8)
    return phi, r


def _rescale_linear(array, new_min, new_max):
    epsilon = 1e-8  # or something smaller depending on your precision needs
    minimum, maximum = np.min(array), np.max(array)
    m = (new_max - new_min) / (maximum - minimum + epsilon)
    b = new_min - m * minimum
    return m * array + b


def _inpter2(Eij, k=10):
    nx, ny = Eij.shape
    x  = np.linspace(0,nx-1,nx)
    y  = np.linspace(0,ny-1,ny)
    xq = np.linspace(0,nx-1,nx*k)
    yq = np.linspace(0,ny-1,ny*k)
    f = interp2d(x,y,np.transpose(Eij),kind='linear')  # changed inter2d needs (m,n, (n x m)) so transpose is needed
    return f(xq, yq)


def _get_lv2rv_angle(mask):
    cx_rv, cy_rv = center_of_mass(mask > 1)[:2] # get center of mass of RV
    cx_lv, cy_lv = center_of_mass(mask == 1)[:2]  # get center of mass of LV
    phi_angle = _py_ang([cx_rv - cx_lv, cy_rv - cy_lv], [0, 1])
    return phi_angle



def _write(ax, mu, j, theta_i, i, width=2):
    xi, yi = polar2cart(0, theta_i)
    xf, yf = polar2cart(35, theta_i)

    l = Line2D([40 - xi, 40 - xf], [40 - yi, 40 - yf], color='black', linewidth=width)
    ax.add_line(l)
    xi, yi = polar2cart(30, theta_i + 2 * np.pi / 12)
    ax.text(40 - xi - .3, 40 - yi, '%d' % (mu[j][i]), weight='bold', fontsize=14)


def write(ax, mu, j, width=2):
    if j > 1:
        for i in range(6):
            theta_i = 2 * np.pi - i * 60 * np.pi / 180 + 2 * 60 * np.pi / 180
            _write(ax, mu, j, theta_i, i)
    if j == 1:
        for i in range(4):
            theta_i = i * 90 * np.pi / 180 - 45 * np.pi / 180
            _write(ax, mu, j, theta_i, i)
    if j == 0:
        ax.text(40 - .3, 40, '%d' % (mu[j][0]), weight='bold', fontsize=14)

def polar2cart(r, theta):
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return x, y

def roll(x, rx, ry):
    x = np.roll(x, rx, axis=0)
    return np.roll(x, ry, axis=1)


def roll_to_center(x, cx, cy):
    nx, ny = x.shape[:2]
    return roll(x, int(nx // 2 - cx), int(ny // 2 - cy))

